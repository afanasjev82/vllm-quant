"""Recipe files: the "what" axis of the conversion matrix.

A recipe declares one base model (``recipes/<slug>.toml``) and which schemes it
supports. Everything a conversion needs — model id, loader quirks, calibration
data, ignore patterns, model-card metadata — lives there, so supporting a new
model means dropping in one TOML file plus one card template.
"""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .errors import HyQuantError
from .paths import cards_dir, recipes_dir
from .schemes import SCHEMES, Scheme, resolve_scheme

_DTYPES = ("bfloat16", "float16", "float32")
_DEVICE_MAPS = ("none", "cuda", "cpu", "auto", "auto_offload")
_PIPELINES = ("independent", "sequential", "basic", "datafree")


# --------------------------------------------------------------------------- #
# Schema
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class ModelSpec:
    id: str
    name: str
    architecture: str = "unknown"
    family: str = ""
    params: str = ""
    active_params: str = ""
    license: str = "apache-2.0"
    dtype: str = "bfloat16"
    trust_remote_code: bool = True
    load_context: bool = False
    """Load inside ``llmcompressor.utils.load_context()``.

    Required for models whose experts are stored as fused 3-D parameters (e.g.
    ``hy_v3`` MoE): the hook linearizes them into plain ``nn.Linear`` modules,
    without which a ``targets="Linear"`` recipe silently skips every expert.
    """

    device_map: str = "none"
    low_cpu_mem_usage: bool = False


@dataclass(frozen=True)
class CalibrationSpec:
    dataset: str
    split: str = "train_sft"
    num_samples: int = 256
    max_seq_length: int = 2048


@dataclass(frozen=True)
class QuantSpec:
    ignore: tuple[str, ...] = ()
    pipeline: str | None = None
    moe_calibrate_all_experts: bool = False
    min_tokens_per_module: float | None = None


@dataclass(frozen=True)
class CardSpec:
    repo: str
    template: str
    author: str = "afanasjev"
    tags: tuple[str, ...] = ()
    private: bool = False
    """Create the Hub repository as private (default: public, like the existing cards)."""


@dataclass(frozen=True)
class Recipe:
    slug: str
    path: Path
    model: ModelSpec
    calibration: CalibrationSpec
    quant: QuantSpec
    schemes: tuple[Scheme, ...]
    cards: dict[str, CardSpec] = field(default_factory=dict)

    def card_for(self, scheme: Scheme | str) -> CardSpec | None:
        name = scheme if isinstance(scheme, str) else scheme.name
        return self.cards.get(name)

    def output_name(self, scheme: Scheme) -> str:
        return f"{self.model.name}{scheme.suffix}".replace("/", "-")

    def output_dir(self, scheme: Scheme, root: Path) -> Path:
        return root / self.output_name(scheme)


# --------------------------------------------------------------------------- #
# Parsing helpers
# --------------------------------------------------------------------------- #
def _table(raw: dict[str, Any], key: str, where: str) -> dict[str, Any]:
    value = raw.get(key, {})
    if not isinstance(value, dict):
        raise HyQuantError(f"{where}: [{key}] must be a table")
    return value


def _check_keys(table: dict[str, Any], allowed: set[str], where: str) -> None:
    unknown = set(table) - allowed
    if unknown:
        raise HyQuantError(f"{where}: unknown key(s) {sorted(unknown)}; allowed: {sorted(allowed)}")


def _required_str(table: dict[str, Any], key: str, where: str) -> str:
    value = table.get(key)
    if not isinstance(value, str) or not value:
        raise HyQuantError(f"{where}: missing required string {key!r}")
    return value


def _bool(table: dict[str, Any], key: str, where: str, default: bool) -> bool:
    value = table.get(key, default)
    if not isinstance(value, bool):
        raise HyQuantError(f"{where}: {key!r} must be true or false")
    return value


def _choice(table: dict[str, Any], key: str, where: str, default: str, choices: tuple[str, ...]) -> str:
    value = table.get(key, default)
    if value not in choices:
        raise HyQuantError(f"{where}: {key!r} must be one of {list(choices)}, got {value!r}")
    return value


def _str_list(table: dict[str, Any], key: str, where: str) -> tuple[str, ...]:
    value = table.get(key, [])
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise HyQuantError(f"{where}: {key!r} must be a list of strings")
    return tuple(value)


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #
def load_recipe(path: Path) -> Recipe:
    """Parse and validate a single recipe file."""
    path = Path(path)
    try:
        raw = tomllib.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise HyQuantError(f"recipe not found: {path}") from None
    except tomllib.TOMLDecodeError as exc:
        raise HyQuantError(f"{path}: invalid TOML: {exc}") from None

    where = path.name
    _check_keys(raw, {"slug", "schemes", "model", "calibration", "quant", "cards"}, where)

    model_raw = _table(raw, "model", where)
    _check_keys(
        model_raw,
        {
            "id",
            "name",
            "architecture",
            "family",
            "params",
            "active_params",
            "license",
            "dtype",
            "trust_remote_code",
            "load_context",
            "device_map",
            "low_cpu_mem_usage",
        },
        f"{where} [model]",
    )
    model = ModelSpec(
        id=_required_str(model_raw, "id", f"{where} [model]"),
        name=_required_str(model_raw, "name", f"{where} [model]"),
        architecture=model_raw.get("architecture", "unknown"),
        family=model_raw.get("family", ""),
        params=model_raw.get("params", ""),
        active_params=model_raw.get("active_params", ""),
        license=model_raw.get("license", "apache-2.0"),
        dtype=_choice(model_raw, "dtype", f"{where} [model]", "bfloat16", _DTYPES),
        trust_remote_code=_bool(model_raw, "trust_remote_code", f"{where} [model]", True),
        load_context=_bool(model_raw, "load_context", f"{where} [model]", False),
        device_map=_choice(model_raw, "device_map", f"{where} [model]", "none", _DEVICE_MAPS),
        low_cpu_mem_usage=_bool(model_raw, "low_cpu_mem_usage", f"{where} [model]", False),
    )

    calibration_raw = _table(raw, "calibration", where)
    _check_keys(calibration_raw, {"dataset", "split", "num_samples", "max_seq_length"}, f"{where} [calibration]")
    calibration = CalibrationSpec(
        dataset=_required_str(calibration_raw, "dataset", f"{where} [calibration]"),
        split=calibration_raw.get("split", "train_sft"),
        num_samples=int(calibration_raw.get("num_samples", 256)),
        max_seq_length=int(calibration_raw.get("max_seq_length", 2048)),
    )

    quant_raw = _table(raw, "quant", where)
    _check_keys(
        quant_raw,
        {"ignore", "pipeline", "moe_calibrate_all_experts", "min_tokens_per_module"},
        f"{where} [quant]",
    )
    pipeline = quant_raw.get("pipeline")
    if pipeline is not None and pipeline not in _PIPELINES:
        raise HyQuantError(f"{where} [quant]: 'pipeline' must be one of {list(_PIPELINES)}")
    quant = QuantSpec(
        ignore=_str_list(quant_raw, "ignore", f"{where} [quant]"),
        pipeline=pipeline,
        moe_calibrate_all_experts=_bool(quant_raw, "moe_calibrate_all_experts", f"{where} [quant]", False),
        min_tokens_per_module=quant_raw.get("min_tokens_per_module"),
    )

    scheme_names = _str_list(raw, "schemes", where)
    if not scheme_names:
        raise HyQuantError(f"{where}: 'schemes' must list at least one scheme, e.g. schemes = [\"w4a16\"]")
    schemes = tuple(resolve_scheme(name) for name in scheme_names)
    if len({scheme.name for scheme in schemes}) != len(schemes):
        raise HyQuantError(f"{where}: 'schemes' lists the same scheme twice (aliases are resolved first)")

    cards_raw = _table(raw, "cards", where)
    cards: dict[str, CardSpec] = {}
    for key, card_raw in cards_raw.items():
        scheme = resolve_scheme(key)
        if scheme not in schemes:
            raise HyQuantError(f"{where}: [cards.{key}] targets scheme {scheme.name!r}, which is not in 'schemes'")
        card_where = f"{where} [cards.{key}]"
        if not isinstance(card_raw, dict):
            raise HyQuantError(f"{card_where} must be a table")
        _check_keys(card_raw, {"repo", "template", "author", "tags", "private"}, card_where)
        slug = raw.get("slug") or path.stem
        cards[scheme.name] = CardSpec(
            repo=_required_str(card_raw, "repo", card_where),
            template=card_raw.get("template", f"{slug}-{scheme.name}.md"),
            author=card_raw.get("author", "afanasjev"),
            tags=_str_list(card_raw, "tags", card_where),
            private=_bool(card_raw, "private", card_where, False),
        )

    return Recipe(
        slug=raw.get("slug") or path.stem,
        path=path,
        model=model,
        calibration=calibration,
        quant=quant,
        schemes=schemes,
        cards=cards,
    )


def load_recipes(directory: Path | None = None) -> list[Recipe]:
    """Load every recipe in ``directory`` (defaults to ``recipes/``), sorted by slug."""
    directory = Path(directory) if directory is not None else recipes_dir()
    if not directory.is_dir():
        raise HyQuantError(f"recipes directory not found: {directory}")
    recipes = [load_recipe(path) for path in sorted(directory.glob("*.toml"))]
    if not recipes:
        raise HyQuantError(f"no *.toml recipes in {directory}")
    return recipes


def find_recipe(slug: str, directory: Path | None = None) -> Recipe:
    """Look a recipe up by slug (or by a recipe file path)."""
    candidate = Path(slug)
    if candidate.suffix == ".toml" and candidate.is_file():
        return load_recipe(candidate)
    recipes = load_recipes(directory)
    for recipe in recipes:
        if recipe.slug == slug:
            return recipe
    known = ", ".join(recipe.slug for recipe in recipes)
    raise HyQuantError(f"unknown recipe {slug!r}; available: {known}")


def describe_schemes() -> str:
    return ", ".join(scheme.name for scheme in SCHEMES)


def card_template_path(recipe: Recipe, scheme: Scheme, directory: Path | None = None) -> Path:
    """Resolve a card template, falling back to ``<slug>-<scheme>.md``."""
    card = recipe.card_for(scheme)
    if card is None:
        raise HyQuantError(f"{recipe.path.name}: no [cards.{scheme.name}] section, so no model card to render")
    base = Path(directory) if directory is not None else cards_dir()
    return base / card.template
