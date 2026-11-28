"""Core conversion pipeline: recipe + scheme -> compressed-tensors checkpoint.

This module is the only place that touches ``torch`` / ``transformers`` /
``llmcompressor``. All imports of those packages happen inside functions so the
metadata-only commands (``list``, ``card``, ``convert --dry-run``) work without a
GPU, without CUDA libraries and without paying llm-compressor's import cost.

Nothing here knows about a specific model family: model-specific behaviour is
expressed in the recipe (``load_context``, ``pipeline``, ``ignore``, calibration).
"""

from __future__ import annotations

import os
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from . import cards
from .errors import HyQuantError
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


# --------------------------------------------------------------------------- #
# Preflight
# --------------------------------------------------------------------------- #
def check_hardware(scheme: Scheme) -> None:
    """Fail fast when the scheme cannot run on this machine."""
    if not scheme.requires_blackwell:
        return

    import torch

    if not torch.cuda.is_available():
        raise HyQuantError(f"scheme {scheme.name!r} needs an NVIDIA Blackwell GPU, but no CUDA device was found")
    capability = torch.cuda.get_device_capability()
    if capability < (10, 0):
        raise HyQuantError(
            f"scheme {scheme.name!r} needs an NVIDIA Blackwell GPU (compute capability >= 10.0), "
            f"but {torch.cuda.get_device_name()} reports sm_{capability[0]}{capability[1]}"
        )


# --------------------------------------------------------------------------- #
# Model / data loading
# --------------------------------------------------------------------------- #
def _resolve_device_map(recipe: Recipe, override: str | None) -> str | None:
    value = override if override is not None else recipe.model.device_map
    return None if value == "none" else value


def _load_model(recipe: Recipe, device_map: str | None):
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model_kwargs: dict[str, object] = {
        "dtype": getattr(torch, recipe.model.dtype),
        "device_map": device_map,
        "trust_remote_code": recipe.model.trust_remote_code,
    }
    if recipe.model.low_cpu_mem_usage:
        model_kwargs["low_cpu_mem_usage"] = True

    tokenizer = AutoTokenizer.from_pretrained(recipe.model.id, trust_remote_code=recipe.model.trust_remote_code)

    if recipe.model.load_context:
        from llmcompressor.utils import load_context

        with load_context():
            model = AutoModelForCausalLM.from_pretrained(recipe.model.id, **model_kwargs)
    else:
        model = AutoModelForCausalLM.from_pretrained(recipe.model.id, **model_kwargs)

    return model, tokenizer


def _assert_experts_linearized(recipe: Recipe, model) -> str:
    """Catch the silent no-op where fused MoE expert weights are never quantized.

    ``hy_v3``-style models keep routed experts as 3-D parameters. A
    ``targets="Linear"`` recipe cannot see them, so the conversion would report
    success while leaving every expert in bfloat16.

    Returns a short description of the MoE modules that were linearized, for the
    report.
    """
    try:
        from llmcompressor.modeling.moe.linearize import get_linearized_moes, get_non_linearized_moes
    except ImportError:  # pragma: no cover - private helper moved upstream
        return ""

    remaining = [name for name, _ in get_non_linearized_moes(model)]
    if remaining and recipe.quant.moe_calibrate_all_experts:
        raise HyQuantError(
            f"{recipe.slug}: {len(remaining)} MoE module(s) still hold fused expert weights "
            f"(e.g. {remaining[0]}); set load_context = true in [model] so llm-compressor can "
            f"linearize the experts before calibration"
        )
    linearized = [name for name, _ in get_linearized_moes(model)]
    return f"{len(linearized)} MoE module(s) linearized" if linearized else ""


def _format_prompt(tokenizer, prompt: str, target_lang: str, source_text: str) -> str:
    content = prompt.format(target_lang=target_lang, source_text=source_text)
    return tokenizer.apply_chat_template([{"role": "user", "content": content}], tokenize=False)


def _load_pair_calibration(recipe: Recipe, tokenizer):
    """Build the multilingual set from ``[[pairs]]`` across one dataset's configs.

    Each pair reads only as many rows as it needs, and emits both directions when
    ``bidirectional`` so one ``en-de`` config covers English->German and
    German->English.
    """
    from datasets import Dataset, load_dataset

    from .calibration import language_name

    calibration = recipe.calibration
    per_direction = calibration.rows_per_direction
    rows: list[dict[str, str]] = []

    for pair in calibration.pairs:
        source_code, target_code = pair.codes
        try:
            subset = load_dataset(
                str(calibration.dataset), pair.config, split=f"{calibration.split}[:{per_direction}]"
            )
        except Exception as exc:  # noqa: BLE001 - surfaced as one readable error
            raise HyQuantError(
                f"{calibration.dataset}: could not load config {pair.config!r} "
                f"(split {calibration.split!r}): {exc}"
            ) from None
        if "translation" not in subset.column_names:
            raise HyQuantError(
                f"{calibration.dataset}/{pair.config}: expected a 'translation' column for [[pairs]], "
                f"got {subset.column_names}"
            )
        for row in subset:
            translation = row["translation"]
            for src, tgt in pair.directions:
                text = translation.get(src)
                if not text:
                    continue
                rows.append({"text": _format_prompt(tokenizer, calibration.prompt, language_name(tgt), text)})

    if not rows:
        raise HyQuantError(
            f"{calibration.dataset}: the configured [[pairs]] produced no samples; "
            f"check that the configs and split exist"
        )
    dataset = Dataset.from_list(rows).shuffle(seed=42)
    return dataset.select(range(min(calibration.num_samples, len(dataset))))


def _load_calibration(recipe: Recipe, tokenizer):
    calibration = recipe.calibration
    if calibration.pairs:
        return _load_pair_calibration(recipe, tokenizer)

    from datasets import load_dataset

    if calibration.path:
        from .paths import project_root

        source = str((project_root() / calibration.path).resolve())
        dataset = load_dataset("json", data_files=source, split="train")
    else:
        split = f"{calibration.split}[:{calibration.num_samples}]"
        dataset = load_dataset(str(calibration.dataset), split=split)

    if "messages" in dataset.column_names:
        dataset = dataset.map(
            lambda batch: {"text": tokenizer.apply_chat_template(batch["messages"], tokenize=False)}
        )
    elif calibration.text_column not in dataset.column_names:
        raise HyQuantError(
            f"{calibration.source}: no {calibration.text_column!r} or 'messages' column "
            f"({dataset.column_names}); set [calibration] text_column to the column holding raw text"
        )
    return dataset


def _oneshot_kwargs(recipe: Recipe, scheme: Scheme, model, dataset, output_dir: Path, num_samples: int, seq_len: int):
    kwargs: dict[str, object] = {
        "model": model,
        "dataset": dataset,
        "recipe": build_modifier(scheme, recipe.quant.ignore, recipe.quant.gptq),
        "max_seq_length": seq_len,
        "output_dir": str(output_dir),
    }
    # With packing, `num_samples` counts source rows while the dataset holds far
    # fewer sequences. Passing the row count only produces a misleading "requested
    # N samples but the dataset has M" warning -- and *omitting* the argument is
    # worse: llm-compressor then falls back to its own default of 512, silently
    # truncating the packed set. None means "consume the whole dataset".
    kwargs["num_calibration_samples"] = None if recipe.calibration.concatenate_data else num_samples
    if recipe.quant.pipeline:
        kwargs["pipeline"] = recipe.quant.pipeline
    if recipe.quant.moe_calibrate_all_experts:
        kwargs["moe_calibrate_all_experts"] = True
    if recipe.quant.min_tokens_per_module is not None:
        kwargs["min_tokens_per_module"] = recipe.quant.min_tokens_per_module
    if recipe.calibration.concatenate_data:
        kwargs["concatenate_data"] = True
    return kwargs


# --------------------------------------------------------------------------- #
# Reporting helpers
# --------------------------------------------------------------------------- #
def _scheme_detail(scheme: Scheme) -> str:
    return f"{scheme.modifier}({scheme.scheme_id}) · {scheme.title}"


def _header(reporter: Reporter, recipe: Recipe, scheme: Scheme, *, dry_run: bool) -> None:
    title = f"{recipe.slug} · {scheme.name}" + ("  (dry run)" if dry_run else "")
    reporter.rule(title)


def _plan_rows(recipe: Recipe, scheme: Scheme, models_root: Path, samples: int, seq_len: int, device_map: str | None):
    output_dir = recipe.output_dir(scheme, models_root)
    calibration = recipe.calibration
    effective_device_map = device_map if device_map is not None else recipe.model.device_map
    model_detail = f"{recipe.model.dtype} · device_map {effective_device_map}"
    if recipe.model.load_context:
        model_detail += " · load_context"
    rows = [
        ("model", f"{recipe.model.id}  ({model_detail})"),
        ("scheme", _scheme_detail(scheme)),
        ("ignore", ", ".join(recipe.quant.ignore) or "none"),
        ("calibration", f"{samples} samples · {calibration.source} · max_seq_length {seq_len}"),
        ("oneshot", ", ".join(tuning for tuning in (
            f"pipeline={recipe.quant.pipeline or 'independent'}",
            "concatenate_data" if recipe.calibration.concatenate_data else "",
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
    samples = num_samples or recipe.calibration.num_samples
    seq_len = max_seq_length or recipe.calibration.max_seq_length
    output_dir = recipe.output_dir(scheme, models_root)

    if seq_len < scheme.min_seq_len:
        raise HyQuantError(f"scheme {scheme.name!r} needs max_seq_length >= {scheme.min_seq_len}")

    rows, output_dir = _plan_rows(recipe, scheme, models_root, samples, seq_len, device_map)
    _header(reporter, recipe, scheme, dry_run=dry_run)
    reporter.kv(rows)

    if dry_run:
        return ConversionResult(recipe.slug, scheme.name, output_dir)

    card_path = cards.card_destination(recipe, scheme, models_root) if write_card else None

    if looks_converted(output_dir) and not force:
        refreshed = cards.write_card(recipe, scheme, card_path, models_root=models_root) if card_path else None
        reporter.line()
        reporter.done(
            f"{output_dir.name} already converted - nothing to do",
            [("card", f"{shorten(refreshed)} (refreshed)" if refreshed else "not written"),
             ("redo", f"hy-quant convert {recipe.slug} -s {scheme.name} --force")],
        )
        return ConversionResult(recipe.slug, scheme.name, output_dir, skipped=True, card=refreshed)

    check_hardware(scheme)
    if output_dir.exists() and any(output_dir.glob("*.safetensors")):
        reporter.step("note", f"{output_dir.name} already holds weights and will be overwritten", tag_color="\033[33m")
    output_dir.mkdir(parents=True, exist_ok=True)
    reporter.line()

    effective_device_map = _resolve_device_map(recipe, device_map)
    reporter.step("load", recipe.model.id, f"dtype {recipe.model.dtype} · device_map {effective_device_map}", "\033[36m")
    with reporter.phase("load") as slot:
        model, tokenizer = _load_model(recipe, effective_device_map)
        moe_note = _assert_experts_linearized(recipe, model)
        if moe_note:
            slot["detail"] = moe_note

    reporter.step("data", recipe.calibration.source, f"{samples} samples", "\033[36m")
    with reporter.phase("data") as slot:
        dataset = _load_calibration(recipe, tokenizer)
        slot["detail"] = f"{len(dataset)} rows"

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

    reporter.step("quant", _scheme_detail(scheme), "this is the slow part", "\033[35m")
    with reporter.phase("quant") as slot:
        oneshot(**_oneshot_kwargs(recipe, scheme, model, dataset, output_dir, samples, seq_len))
        quantised = sum(1 for _ in output_dir.glob("*.safetensors"))
        slot["detail"] = f"{quantised} shard(s) written"

    reporter.step("save", "tokenizer + model card", "", "\033[36m")
    with reporter.phase("save") as slot:
        tokenizer.save_pretrained(output_dir)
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
    extra.append(("publish", f"hy-quant upload {recipe.slug} -s {scheme.name}"))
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
