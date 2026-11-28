"""Core conversion pipeline: recipe + scheme -> compressed-tensors checkpoint.

This module is the only place that touches ``torch`` / ``transformers`` /
``llmcompressor``. All imports of those packages happen inside functions so the
metadata-only commands (``list``, ``card``, ``convert --dry-run``) work without a
GPU, without CUDA libraries and without paying llm-compressor's import cost.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from . import cards
from .errors import HyQuantError
from .recipes import Recipe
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

    @property
    def name(self) -> str:
        return self.output_dir.name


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


def describe_plan(
    recipe: Recipe,
    scheme: Scheme,
    *,
    models_root: Path,
    num_samples: int | None = None,
    max_seq_length: int | None = None,
    device_map: str | None = None,
    write_card: bool = True,
) -> list[str]:
    """Human-readable summary of what a conversion would do (used by --dry-run)."""
    output_dir = recipe.output_dir(scheme, models_root)
    samples = num_samples or recipe.calibration.num_samples
    seq_len = max_seq_length or recipe.calibration.max_seq_length
    effective_device_map = device_map if device_map is not None else recipe.model.device_map

    flags = [f"pipeline={recipe.quant.pipeline or 'independent'}"]
    if recipe.quant.moe_calibrate_all_experts:
        flags.append("moe_calibrate_all_experts=True")
    if recipe.quant.min_tokens_per_module is not None:
        flags.append(f"min_tokens_per_module={recipe.quant.min_tokens_per_module}")

    card_spec = recipe.card_for(scheme)
    lines = [
        f"{output_dir.name}",
        f"model        {recipe.model.id} (dtype {recipe.model.dtype}, device_map {effective_device_map}"
        f"{', load_context' if recipe.model.load_context else ''})",
        f"scheme       {scheme.name} — {scheme.title}",
        f"modifier     {scheme.modifier}(scheme={scheme.scheme_id}, targets=Linear)",
        f"ignore       {', '.join(recipe.quant.ignore) or 'none'}",
        f"calibration  {recipe.calibration.dataset} {recipe.calibration.split}[:{samples}], "
        f"max_seq_length {seq_len}",
        f"oneshot      {', '.join(flags)}",
        f"output       {output_dir}",
    ]
    if write_card:
        template = card_spec.template if card_spec else "none (no [cards] section)"
        lines.append(f"card         {template} -> README.md")
    return lines


# --------------------------------------------------------------------------- #
# Model / data loading
# --------------------------------------------------------------------------- #
def _resolve_device_map(recipe: Recipe, override: str | None) -> str | None:
    value = override if override is not None else recipe.model.device_map
    return None if value == "none" else value


def _load_model(recipe: Recipe, device_map: str | None):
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


def _assert_experts_linearized(recipe: Recipe, model) -> None:
    """Catch the silent no-op where fused MoE expert weights are never quantized.

    ``hy_v3``-style models keep routed experts as 3-D parameters. A
    ``targets="Linear"`` recipe cannot see them, so the conversion would report
    success while leaving every expert in bfloat16.
    """
    if not recipe.quant.moe_calibrate_all_experts:
        return
    try:
        from llmcompressor.modeling.moe.linearize import get_non_linearized_moes
    except ImportError:  # pragma: no cover - private helper moved upstream
        return

    remaining = [name for name, _ in get_non_linearized_moes(model)]
    if remaining:
        raise HyQuantError(
            f"{recipe.path.name}: {len(remaining)} MoE module(s) still hold fused expert weights "
            f"(e.g. {remaining[0]}); set load_context = true in [model] so llm-compressor can "
            f"linearize the experts before calibration"
        )


def _load_calibration(recipe: Recipe, tokenizer, num_samples: int):
    from datasets import load_dataset

    split = f"{recipe.calibration.split}[:{num_samples}]"
    dataset = load_dataset(recipe.calibration.dataset, split=split)

    if "messages" in dataset.column_names:
        dataset = dataset.map(
            lambda batch: {"text": tokenizer.apply_chat_template(batch["messages"], tokenize=False)}
        )
    elif "text" not in dataset.column_names:
        raise HyQuantError(
            f"{recipe.calibration.dataset}: split {split!r} has neither 'messages' nor 'text' columns "
            f"({dataset.column_names}); add a [calibration] mapping or pick another dataset"
        )
    return dataset


def _oneshot_kwargs(
    recipe: Recipe, scheme: Scheme, model, dataset, output_dir: Path, num_samples: int, seq_len: int
):
    kwargs: dict[str, object] = {
        "model": model,
        "dataset": dataset,
        "recipe": build_modifier(scheme, recipe.quant.ignore),
        "max_seq_length": seq_len,
        "num_calibration_samples": num_samples,
        "output_dir": str(output_dir),
    }
    if recipe.quant.pipeline:
        kwargs["pipeline"] = recipe.quant.pipeline
    if recipe.quant.moe_calibrate_all_experts:
        kwargs["moe_calibrate_all_experts"] = True
    if recipe.quant.min_tokens_per_module is not None:
        kwargs["min_tokens_per_module"] = recipe.quant.min_tokens_per_module
    return kwargs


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
    cards_root: Path | None = None,
    progress: Progress = print,
) -> ConversionResult:
    """Quantize one base model with one scheme and write the next to its card."""
    started = time.monotonic()
    samples = num_samples or recipe.calibration.num_samples
    seq_len = max_seq_length or recipe.calibration.max_seq_length
    output_dir = recipe.output_dir(scheme, models_root)

    if seq_len < scheme.min_seq_len:
        raise HyQuantError(f"scheme {scheme.name!r} needs max_seq_length >= {scheme.min_seq_len}")

    if dry_run:
        for index, line in enumerate(
            describe_plan(
                recipe,
                scheme,
                models_root=models_root,
                num_samples=samples,
                max_seq_length=seq_len,
                device_map=device_map,
                write_card=write_card,
            )
        ):
            progress(f"{'plan  ' if index == 0 else '      '}{line}")
        return ConversionResult(recipe.slug, scheme.name, output_dir)

    card_path = cards.card_destination(recipe, scheme, models_root) if write_card else None

    if looks_converted(output_dir) and not force:
        refreshed = None
        if card_path is not None:
            refreshed = cards.write_card(
                recipe, scheme, card_path, models_root=models_root, cards_root=cards_root
            )
        progress(f"skip  {output_dir.name}: weights already present (--force to redo), card refreshed")
        return ConversionResult(recipe.slug, scheme.name, output_dir, skipped=True, card=refreshed)

    check_hardware(scheme)

    if output_dir.exists() and any(output_dir.glob("*.safetensors")):
        progress(f"note  {output_dir.name} already holds weights; they will be overwritten")
    output_dir.mkdir(parents=True, exist_ok=True)

    effective_device_map = _resolve_device_map(recipe, device_map)
    progress(f"load  {recipe.model.id} (dtype {recipe.model.dtype}, device_map {effective_device_map})")
    model, tokenizer = _load_model(recipe, effective_device_map)
    _assert_experts_linearized(recipe, model)

    progress(f"data  {recipe.calibration.dataset} {recipe.calibration.split}[:{samples}]")
    dataset = _load_calibration(recipe, tokenizer, samples)

    from llmcompressor import oneshot

    kwargs = _oneshot_kwargs(recipe, scheme, model, dataset, output_dir, samples, seq_len)

    progress(f"quant {scheme.modifier}({scheme.scheme_id}) — this is the slow part")
    oneshot(**kwargs)
    tokenizer.save_pretrained(output_dir)

    if card_path is not None:
        cards.write_card(recipe, scheme, card_path, models_root=models_root, cards_root=cards_root)

    elapsed = time.monotonic() - started
    progress(f"done  {output_dir} ({elapsed / 60:.1f} min)")
    if card_path is not None:
        progress(f"      card {card_path}")
    card_spec = recipe.card_for(scheme)
    if card_spec is not None:
        progress(f"      publish  hf upload {card_spec.repo} {output_dir} --repo-type model")

    return ConversionResult(
        recipe.slug,
        scheme.name,
        output_dir,
        card=card_path,
        seconds=elapsed,
    )
