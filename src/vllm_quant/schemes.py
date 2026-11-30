"""Quantization schemes: the "how" axis of the conversion matrix.

A scheme owns everything that is independent of the base model: the
llm-compressor modifier to build, the output-directory suffix and the metadata
that ends up in a model card. Adding a scheme (FP8, W8A8, AWQ, ...) means adding
one entry to ``SCHEMES`` and nothing else.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

from .errors import VllmQuantError


@dataclass(frozen=True)
class Scheme:
    name: str
    """Canonical identifier, also used as the ``[cards.<name>]`` TOML key."""

    title: str
    """One-line human description, e.g. ``W4A16 (GPTQ, group size 128)``."""

    scheme_id: str
    """Value passed to the llm-compressor modifier's ``scheme=`` argument."""

    suffix: str
    """Suffix appended to the base-model name to form the output directory."""

    modifier: str
    """Which llm-compressor modifier implements this scheme."""

    summary: str
    """Short prose for model cards."""

    aliases: Sequence[str] = field(default_factory=tuple)
    """Accepted spellings on the command line."""

    requires_blackwell: bool = False
    """Whether calibration needs a Blackwell GPU (compute capability >= 10.0)."""

    min_seq_len: int = 0
    """Smallest ``max_seq_length`` the scheme accepts (0 = no minimum)."""


W4A16 = Scheme(
    name="w4a16",
    title="W4A16 (GPTQ, group size 128, Marlin kernels)",
    scheme_id="W4A16",
    suffix="-W4A16-Marlin",
    modifier="GPTQModifier",
    summary=(
        "**W4A16 (4-bit integer weights, 16-bit activations)** GPTQ quantized checkpoint, "
        "stored in the `compressed-tensors` format for fast **Marlin** kernel execution on "
        "NVIDIA GPUs (including 24 GB cards such as the RTX 3090 / 4090)."
    ),
    aliases=("w4a16-marlin", "marlin", "merlin", "gptq", "int4"),
)

NVFP4 = Scheme(
    name="nvfp4",
    title="NVFP4 (W4A4, E2M1 data + E4M3 block scales)",
    scheme_id="NVFP4",
    suffix="-NVFP4",
    modifier="QuantizationModifier",
    summary=(
        "Calibrated **NVFP4 (`W4A4` — E2M1 weights & activations with E4M3 micro-block scales)** "
        "quantized checkpoint, stored in the `compressed-tensors` format for NVIDIA Blackwell GPUs "
        "(DGX Spark GB10, RTX 5090, B200)."
    ),
    aliases=("fp4", "w4a4", "nvfp4-a4"),
    requires_blackwell=True,
)

SCHEMES: tuple[Scheme, ...] = (W4A16, NVFP4)

_BY_NAME = {
    alias: scheme for scheme in SCHEMES for alias in (scheme.name, *scheme.aliases)
}


def resolve_scheme(name: str) -> Scheme:
    """Map a user-supplied scheme name or alias onto a :class:`Scheme`."""
    try:
        return _BY_NAME[name.strip().lower()]
    except KeyError:
        known = ", ".join(sorted(_BY_NAME))
        raise VllmQuantError(
            f"unknown scheme {name!r}; known schemes and aliases: {known}"
        ) from None


def build_modifier(scheme: Scheme, ignore: Sequence[str], gptq=None):
    """Instantiate the llm-compressor modifier for ``scheme``.

    Imports are intentionally local: ``vllm-quant list``, ``vllm-quant card`` and
    ``convert --dry-run`` must stay fast and work on machines without CUDA.
    """
    from llmcompressor.modifiers.quantization import GPTQModifier, QuantizationModifier

    modifiers = {
        "GPTQModifier": GPTQModifier,
        "QuantizationModifier": QuantizationModifier,
    }
    try:
        modifier_cls = modifiers[scheme.modifier]
    except KeyError:  # pragma: no cover - guards against a half-added scheme
        raise VllmQuantError(
            f"scheme {scheme.name!r} names an unknown modifier {scheme.modifier!r}"
        ) from None

    kwargs = {"targets": "Linear", "scheme": scheme.scheme_id, "ignore": list(ignore)}
    if scheme.modifier == "GPTQModifier" and gptq is not None:
        kwargs |= {
            "block_size": gptq.block_size,
            "dampening_frac": gptq.dampening_frac,
            "actorder": None if gptq.actorder == "none" else gptq.actorder,
        }
    return modifier_cls(**kwargs)
