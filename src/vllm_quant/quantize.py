"""Core conversion pipeline: recipe + scheme -> compressed-tensors checkpoint.

This module is the only place that touches ``torch`` / ``transformers`` /
``llmcompressor``. All imports of those packages happen inside functions so the
metadata-only commands (``list``, ``card``, ``convert --dry-run``) work without a
GPU, without CUDA libraries and without paying llm-compressor's import cost.

Nothing here knows about a specific model family: model-specific behaviour is
expressed in the recipe (``load_context``, ``pipeline``, ``ignore``, calibration).
"""

from __future__ import annotations

import json
import os
import time
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from pathlib import Path

from . import calibration, cards
from .calibration import CalibrationSet, CalibrationSpec
from .errors import VllmQuantError
from .recipes import Recipe
from .report import Phase, Reporter, format_bytes, format_duration, shorten
from .schemes import Scheme, build_modifier

Progress = Callable[[str], None]


@dataclass
class ConversionResult:
    slug: str
    scheme: str
    output_dir: Path
    skipped: bool = False
    card: Path | None = None
    seconds: float = 0.0
    files: int = 0
    bytes: int = 0
    phases: list[Phase] = field(default_factory=list)

    @property
    def name(self) -> str:
        return self.output_dir.name


def inventory(directory: Path) -> tuple[list[Path], int]:
    """Files and total bytes in a converted output."""
    files = [path for path in sorted(directory.rglob("*")) if path.is_file()]
    return files, sum(path.stat().st_size for path in files)


def looks_converted(directory: Path) -> bool:
    """A checkpoint is considered converted once the weight file(s) are on disk."""
    return (directory / "model.safetensors").is_file() or (directory / "model.safetensors.index.json").is_file()


CALIBRATION_RECORD = "calibration.json"
"""Written next to the weights: what they were calibrated with."""


def _write_calibration_record(recipe: Recipe, data: CalibrationSet, output_dir: Path) -> None:
    record = {
        "recipe": recipe.calibration.signature(),
        "rows": data.rows,
        "tokens": data.tokens,
        "sequences": data.sequences,
        "sha256": data.sha256,
    }
    (output_dir / CALIBRATION_RECORD).write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")


def calibration_is_current(recipe: Recipe, directory: Path) -> bool:
    """Whether the weights in ``directory`` were calibrated the way ``recipe`` says now.

    The model card is rendered from the recipe, so a card is only truthful for
    weights whose record matches. Only the [calibration] settings are compared
    (not [quant], the scheme, or the tokenizer). Outputs without a record predate
    it and count as not current, and so does a run made with --num-samples or
    --max-seq-length, which differs from the catalog on purpose.
    """
    try:
        record = json.loads((directory / CALIBRATION_RECORD).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return isinstance(record, dict) and record.get("recipe") == recipe.calibration.signature()


# --------------------------------------------------------------------------- #
# Preflight
# --------------------------------------------------------------------------- #
def check_hardware(scheme: Scheme) -> None:
    """Fail fast when the scheme cannot run on this machine."""
    if not scheme.requires_blackwell:
        return

    import torch

    if not torch.cuda.is_available():
        raise VllmQuantError(f"scheme {scheme.name!r} needs an NVIDIA Blackwell GPU, but no CUDA device was found")
    capability = torch.cuda.get_device_capability()
    if capability < (10, 0):
        raise VllmQuantError(
            f"scheme {scheme.name!r} needs an NVIDIA Blackwell GPU (compute capability >= 10.0), "
            f"but {torch.cuda.get_device_name()} reports sm_{capability[0]}{capability[1]}"
        )


# --------------------------------------------------------------------------- #
# Model / data loading
# --------------------------------------------------------------------------- #
def _resolve_device_map(recipe: Recipe, override: str | None) -> str | None:
    value = override if override is not None else recipe.model.device_map
    return None if value == "none" else value


def _load_tokenizer(recipe: Recipe):
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(recipe.model.id, trust_remote_code=recipe.model.trust_remote_code)


def build_calibration(recipe: Recipe, tokenizer=None) -> CalibrationSet:
    """The exact calibration set a conversion of ``recipe`` would use (tokenizer only, no weights)."""
    return calibration.build(recipe.calibration, tokenizer or _load_tokenizer(recipe))


def _load_model(recipe: Recipe, device_map: str | None):
    import torch
    from transformers import AutoModelForCausalLM

    model_kwargs: dict[str, object] = {
        "dtype": getattr(torch, recipe.model.dtype),
        "device_map": device_map,
        "trust_remote_code": recipe.model.trust_remote_code,
    }
    if recipe.model.low_cpu_mem_usage:
        model_kwargs["low_cpu_mem_usage"] = True

    if recipe.model.load_context:
        from llmcompressor.utils import load_context

        with load_context():
            return AutoModelForCausalLM.from_pretrained(recipe.model.id, **model_kwargs)
    return AutoModelForCausalLM.from_pretrained(recipe.model.id, **model_kwargs)


MOE_CHECK_PARTIAL = "llm-compressor's fused-MoE detection is unavailable; only parameter shapes were checked"


def _fused_expert_parameters(model) -> list[str]:
    """Fused expert weights, found by shape instead of by module class.

    transformers' ``use_experts_implementation`` classes (hy_v3 among them) store
    fused experts as 3-D ``gate_up_proj`` / ``up_proj`` / ``down_proj`` parameters,
    one slice per expert. A projection the recipe can quantize is an ``nn.Linear``,
    whose parameter is a 2-D ``<name>_proj.weight``, so the two cannot be confused.

    Other fused layouts are not found: JetMoe keeps its experts in a 3-D ``weight``
    and DBRX in 2-D ``w1`` / ``v1`` / ``w2``.
    """
    from compressed_tensors.offload import disable_onloading

    # Only shapes and dtypes are read. Without this, a model loaded under load_context
    # with part of it offloaded would copy every offloaded parameter to the GPU at once.
    with disable_onloading():
        return [
            name
            for name, parameter in model.named_parameters()
            if parameter.ndim == 3 and parameter.is_floating_point() and name.rpartition(".")[2].endswith("_proj")
        ]


def _assert_experts_linearized(recipe: Recipe, model) -> str:
    """Refuse to calibrate a model that still holds fused MoE expert weights.

    ``hy_v3``-style models keep routed experts as 3-D parameters, which a
    ``targets="Linear"`` recipe cannot see; ``load_context = true`` turns them into
    ``nn.Linear`` modules while loading. Two things can go wrong without this check,
    and every recipe is stopped for both, whatever its [quant] settings:

    * llm-compressor recognises the fused modules: ``oneshot`` then linearizes the
      loaded model itself, announced by a progress bar and a warning that this
      project sends to the log file. No catalog output was built that way.
    * llm-compressor does not recognise them (an expert class it has no converter
      for): nothing linearizes them and the conversion finishes with every expert
      left in the original precision. Only the shape scan catches this one, and
      only for the layout described in ``_fused_expert_parameters``.

    Returns a short note on the MoE modules for the report ("" for a dense model).
    """
    try:
        from llmcompressor.modeling.moe.linearize import get_linearized_moes, get_non_linearized_moes
    except ImportError:  # private helpers: a later llm-compressor may move them
        get_linearized_moes = get_non_linearized_moes = None

    recognised = get_non_linearized_moes(model) if get_non_linearized_moes is not None else []
    if recognised:
        name, module = recognised[0]
        fix = (
            f"load_context = true left {type(module).__name__} fused: llm-compressor's load-time "
            f"linearization did not cover that class; check the llm-compressor and transformers versions"
            if recipe.model.load_context
            else "set load_context = true in [model] so llm-compressor linearizes the experts while loading"
        )
        raise VllmQuantError(
            f"{recipe.slug}: {len(recognised)} MoE module(s) still hold fused expert weights (e.g. {name}); {fix}"
        )

    stray = _fused_expert_parameters(model)
    if stray:
        # With the detection available, load_context has nothing to offer: it linearizes
        # exactly the modules the detection finds.
        advice = (
            "; set load_context = true in [model]"
            if get_non_linearized_moes is None and not recipe.model.load_context
            else ""
        )
        raise VllmQuantError(
            f"{recipe.slug}: {len(stray)} parameter(s) hold fused expert weights that llm-compressor did not "
            f"linearize (e.g. {stray[0]}); a targets=\"Linear\" recipe would leave them unquantized{advice}"
        )

    if get_linearized_moes is None:
        return MOE_CHECK_PARTIAL
    linearized = get_linearized_moes(model)
    return f"{len(linearized)} MoE module(s) linearized" if linearized else ""


def _oneshot_kwargs(recipe: Recipe, scheme: Scheme, model, data: CalibrationSet, output_dir: Path):
    kwargs: dict[str, object] = {
        "model": model,
        # Already tokenized (and packed, when the recipe asks for it) by
        # calibration.build(); llm-compressor uses an `input_ids` dataset as is.
        "dataset": data.dataset,
        "recipe": build_modifier(scheme, recipe.quant.ignore, recipe.quant.gptq),
        "max_seq_length": recipe.calibration.max_seq_length,
        "output_dir": str(output_dir),
        # A packed set holds far fewer sequences than `num_samples` rows and must be
        # consumed whole. Omitting the argument is not an option: llm-compressor
        # then applies its own default of 512 and silently truncates a larger set.
        "num_calibration_samples": None if data.packed else recipe.calibration.num_samples,
    }
    if recipe.quant.pipeline:
        kwargs["pipeline"] = recipe.quant.pipeline
    if recipe.quant.moe_calibrate_all_experts:
        kwargs["moe_calibrate_all_experts"] = True
    if recipe.quant.min_tokens_per_module is not None:
        kwargs["min_tokens_per_module"] = recipe.quant.min_tokens_per_module
    return kwargs


# --------------------------------------------------------------------------- #
# Reporting helpers
# --------------------------------------------------------------------------- #
def _scheme_detail(scheme: Scheme) -> str:
    return f"{scheme.modifier}({scheme.scheme_id}) · {scheme.title}"


def _header(reporter: Reporter, recipe: Recipe, scheme: Scheme, *, dry_run: bool) -> None:
    title = f"{recipe.slug} · {scheme.name}" + ("  (dry run)" if dry_run else "")
    reporter.rule(title)


def _calibration_detail(spec: CalibrationSpec) -> str:
    parts = [f"{spec.num_samples} rows", spec.source, f"max_seq_length {spec.max_seq_length}"]
    if spec.pairs:
        parts.append("prompt + reference" if spec.include_reference else "prompt only")
    if spec.concatenate_data:
        parts.append("packed")
    return " · ".join(parts)


def _plan_rows(recipe: Recipe, scheme: Scheme, models_root: Path, device_map: str | None):
    output_dir = recipe.output_dir(scheme, models_root)
    effective_device_map = device_map if device_map is not None else recipe.model.device_map
    model_detail = f"{recipe.model.dtype} · device_map {effective_device_map}"
    if recipe.model.load_context:
        model_detail += " · load_context"
    rows = [
        ("model", f"{recipe.model.id}  ({model_detail})"),
        ("scheme", _scheme_detail(scheme)),
        ("ignore", ", ".join(recipe.quant.ignore) or "none"),
        ("calibration", _calibration_detail(recipe.calibration)),
        ("oneshot", ", ".join(tuning for tuning in (
            f"pipeline={recipe.quant.pipeline or 'independent'}",
            "moe_calibrate_all_experts" if recipe.quant.moe_calibrate_all_experts else "",
            f"min_tokens_per_module={recipe.quant.min_tokens_per_module}"
            if recipe.quant.min_tokens_per_module is not None else "",
        ) if tuning)),
        ("output", shorten(output_dir)),
    ]
    card = recipe.card_for(scheme)
    if card is not None:
        rows.append(("card", f"{recipe.entry_dir.name}/{card.template} -> README.md"))
    return rows, output_dir


# --------------------------------------------------------------------------- #
# Conversion
# --------------------------------------------------------------------------- #
def convert(
    recipe: Recipe,
    scheme: Scheme,
    *,
    models_root: Path,
    force: bool = False,
    num_samples: int | None = None,
    max_seq_length: int | None = None,
    device_map: str | None = None,
    write_card: bool = True,
    dry_run: bool = False,
    verbose: bool = False,
    reporter: Reporter | None = None,
) -> ConversionResult:
    """Quantize one base model with one scheme, then write the matching model card."""
    reporter = reporter or Reporter()
    reporter.reset()
    started = time.monotonic()
    for name, value in (("--num-samples", num_samples), ("--max-seq-length", max_seq_length)):
        if value is not None and value <= 0:
            raise VllmQuantError(f"{name} must be a positive integer, got {value}")
    # Apply the overrides to the recipe itself, so the plan, the calibration set,
    # the oneshot arguments and the model card all describe the same run.
    recipe = replace(
        recipe,
        calibration=replace(
            recipe.calibration,
            num_samples=recipe.calibration.num_samples if num_samples is None else num_samples,
            max_seq_length=recipe.calibration.max_seq_length if max_seq_length is None else max_seq_length,
        ),
    )
    output_dir = recipe.output_dir(scheme, models_root)

    if recipe.calibration.max_seq_length < scheme.min_seq_len:
        raise VllmQuantError(f"scheme {scheme.name!r} needs max_seq_length >= {scheme.min_seq_len}")

    rows, output_dir = _plan_rows(recipe, scheme, models_root, device_map)
    _header(reporter, recipe, scheme, dry_run=dry_run)
    reporter.kv(rows)

    if dry_run:
        return ConversionResult(recipe.slug, scheme.name, output_dir)

    card_path = cards.card_destination(recipe, scheme, models_root) if write_card else None

    if looks_converted(output_dir) and not force:
        redo = ("redo", f"vllm-quant convert {recipe.slug} -s {scheme.name} --force")
        reporter.line()
        if not calibration_is_current(recipe, output_dir):
            # The card describes the recipe; refreshing it here would put today's
            # calibration on weights that were calibrated with something else.
            reporter.done(
                f"{output_dir.name} was converted with a different calibration - weights and card left as they are",
                [redo],
            )
            return ConversionResult(recipe.slug, scheme.name, output_dir, skipped=True)
        refreshed = cards.write_card(recipe, scheme, card_path, models_root=models_root) if card_path else None
        reporter.done(
            f"{output_dir.name} already converted - nothing to do",
            [("card", f"{shorten(refreshed)} (refreshed)" if refreshed else "not written"), redo],
        )
        return ConversionResult(recipe.slug, scheme.name, output_dir, skipped=True, card=refreshed)

    check_hardware(scheme)
    if output_dir.exists() and any(output_dir.glob("*.safetensors")):
        reporter.step("note", f"{output_dir.name} already holds weights and will be overwritten", tag_color="\033[33m")
    output_dir.mkdir(parents=True, exist_ok=True)
    reporter.line()

    # Data first: it needs only the tokenizer, so a bad profile fails in seconds
    # instead of after a 30B model load.
    reporter.step("data", recipe.calibration.source, f"{recipe.calibration.num_samples} rows", "\033[36m")
    with reporter.phase("data") as slot:
        tokenizer = _load_tokenizer(recipe)
        data = build_calibration(recipe, tokenizer)
        slot["detail"] = f"{data.rows} rows · {data.tokens} tokens · {data.sequences} sequences"

    effective_device_map = _resolve_device_map(recipe, device_map)
    reporter.step("load", recipe.model.id, f"dtype {recipe.model.dtype} · device_map {effective_device_map}", "\033[36m")
    with reporter.phase("load") as slot:
        model = _load_model(recipe, effective_device_map)
        moe_note = _assert_experts_linearized(recipe, model)
        if moe_note:
            slot["detail"] = moe_note
    if moe_note == MOE_CHECK_PARTIAL:
        # The phase table is only printed after a successful run; this has to be seen before the slow part.
        reporter.step("note", moe_note, tag_color="\033[33m")

    from llmcompressor import oneshot
    from llmcompressor.logger import LoggerConfig, configure_logger

    # llm-compressor logs one METRIC line per module, which drowns the report.
    # Keep the console quiet and send the details to a log file next to the output
    # (outside it, so the log never ends up in the Hub repository).
    configure_logger(
        LoggerConfig(
            console_log_level="INFO" if verbose else "ERROR",
            log_file=str(output_dir.parent / f"{output_dir.name}.log"),
            log_file_level="INFO",
            metrics_disabled=not verbose,
        )
    )

    # From here on the directory is being overwritten: drop the record first, so an
    # interrupted run can only ever look stale, never current. The card goes with it:
    # it describes the weights being replaced, and `upload` publishes an existing
    # README.md as it is (it renders one only when none is there).
    (output_dir / CALIBRATION_RECORD).unlink(missing_ok=True)
    (output_dir / "README.md").unlink(missing_ok=True)

    reporter.step("quant", _scheme_detail(scheme), "this is the slow part", "\033[35m")
    with reporter.phase("quant") as slot:
        oneshot(**_oneshot_kwargs(recipe, scheme, model, data, output_dir))
        quantised = sum(1 for _ in output_dir.glob("*.safetensors"))
        slot["detail"] = f"{quantised} shard(s) written"

    reporter.step("save", "tokenizer + model card", "", "\033[36m")
    with reporter.phase("save") as slot:
        tokenizer.save_pretrained(output_dir)
        _write_calibration_record(recipe, data, output_dir)
        if card_path is not None:
            cards.write_card(recipe, scheme, card_path, models_root=models_root)
            slot["detail"] = "README.md from " + (recipe.card_for(scheme).template if recipe.card_for(scheme) else "")

    files, total_bytes = inventory(output_dir)
    elapsed = time.monotonic() - started
    reporter.line()
    reporter.phase_table()

    extra = []
    if card_path is not None:
        extra.append(("card", shorten(card_path)))
    extra.append(("publish", f"vllm-quant upload {recipe.slug} -s {scheme.name}"))
    reporter.done(
        f"{output_dir.name} · {format_bytes(total_bytes)} · {len(files)} files · {format_duration(elapsed)}",
        extra,
    )

    return ConversionResult(
        recipe.slug,
        scheme.name,
        output_dir,
        card=card_path,
        seconds=elapsed,
        files=len(files),
        bytes=total_bytes,
        phases=list(reporter.phases),
    )
