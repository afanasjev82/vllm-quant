"""Recipes: the "what" axis of the conversion matrix.

Each catalog entry is one directory holding everything about one base model::

    catalog/hy-mt3-7b/
        recipe.toml      model id, loader quirks, calibration, ignore list, Hub repos
        w4a16.md         model card template for the w4a16 output
        nvfp4.md         model card template for the nvfp4 output

Keeping the recipe and its cards together means supporting a new model is one
directory, and it is impossible to have a recipe whose cards live somewhere else
or a card with no recipe. Everything a conversion needs lives here, so the
pipeline itself stays model-agnostic.
"""

from __future__ import annotations

import re
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .calibration import PairSpec, Profile, load_profile, rows_per_direction
from .errors import HyQuantError
from .paths import calibration_profiles_dir, catalog_dir, project_root
from .schemes import SCHEMES, Scheme, resolve_scheme

_DTYPES = ("bfloat16", "float16", "float32")
_DEVICE_MAPS = ("none", "cuda", "cpu", "auto", "auto_offload")
_PIPELINES = ("independent", "sequential", "basic", "datafree")
_ACTORDER = ("static", "group", "weight", "dynamic", "none")
_SLUG = re.compile(r"^[a-z0-9][a-z0-9._-]*$")

RECIPE_FILENAME = "recipe.toml"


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
    transformers' ``hy_v3`` MoE): the hook linearizes them into plain ``nn.Linear``
    modules, without which a ``targets="Linear"`` recipe silently skips every
    expert.
    """

    device_map: str = "none"
    low_cpu_mem_usage: bool = False


@dataclass(frozen=True)
class CalibrationSpec:
    dataset: str | None = None
    """Hub dataset id, or ``None`` when a local ``path`` is used instead."""

    path: str | None = None
    """Local JSON/JSONL/CSV/Parquet/plain-text calibration file (relative to the project root)."""

    split: str = "train_sft"
    text_column: str = "text"
    """Column fed to the tokenizer; a ``messages`` column is chat-template formatted instead."""

    num_samples: int = 256
    max_seq_length: int = 2048

    concatenate_data: bool = False
    """Pack short samples into ``max_seq_length`` blocks before calibration."""

    prompt: str | None = None
    """Instruction template with ``{source_text}`` and ``{target_lang}``, applied per pair."""

    pairs: tuple[PairSpec, ...] = ()
    """Translation pairs to mix; empty for a plain text/messages dataset."""

    profile: str | None = None
    """Name of the ``calibration/profiles/<name>.toml`` this spec came from."""

    @property
    def source(self) -> str:
        if self.path:
            return self.path
        if self.pairs:
            directions = sum(len(pair.directions) for pair in self.pairs)
            return f"{self.dataset} [{self.split}] · {len(self.pairs)} pairs / {directions} directions"
        return f"{self.dataset} [{self.split}]"

    @property
    def rows_per_direction(self) -> int:
        directions = sum(len(pair.directions) for pair in self.pairs) or 1
        return max(1, -(-self.num_samples // directions))


@dataclass(frozen=True)
class GptqSpec:
    """GPTQ knobs. Defaults match llm-compressor; overrides go in ``[quant.gptq]``."""

    block_size: int = 128
    dampening_frac: float = 0.01
    actorder: str = "static"
    """``static`` (default), ``group`` (usually the best accuracy/speed trade-off),
    ``weight`` or ``none``."""


@dataclass(frozen=True)
class QuantSpec:
    ignore: tuple[str, ...] = ()
    pipeline: str | None = None
    moe_calibrate_all_experts: bool = False
    min_tokens_per_module: float | None = None
    gptq: GptqSpec = field(default_factory=GptqSpec)


@dataclass(frozen=True)
class CardSpec:
    repo: str
    template: str
    author: str = "afanasjev"
    tags: tuple[str, ...] = ()
    private: bool = False
    """Create the Hub repository as private (default: public)."""


@dataclass(frozen=True)
class Recipe:
    slug: str
    entry_dir: Path
    model: ModelSpec
    calibration: CalibrationSpec
    quant: QuantSpec
    schemes: tuple[Scheme, ...]
    cards: dict[str, CardSpec] = field(default_factory=dict)

    @property
    def path(self) -> Path:
        return self.entry_dir / RECIPE_FILENAME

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


def _int(table: dict[str, Any], key: str, where: str, default: int) -> int:
    value = table.get(key, default)
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise HyQuantError(f"{where}: {key!r} must be a positive integer")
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
# Calibration
# --------------------------------------------------------------------------- #
_CALIBRATION_KEYS = {
    "profile",
    "dataset",
    "path",
    "split",
    "text_column",
    "num_samples",
    "max_seq_length",
    "concatenate_data",
    "prompt",
    "pairs",
}


def _parse_calibration(raw: dict[str, Any], where: str) -> CalibrationSpec:
    """Merge an optional shared profile with this entry's overrides."""
    calibration_raw = _table(raw, "calibration", where)
    _check_keys(calibration_raw, _CALIBRATION_KEYS, f"{where} [calibration]")
    at = f"{where} [calibration]"

    profile: Profile | None = None
    profile_name = calibration_raw.get("profile")
    if profile_name is not None:
        if not isinstance(profile_name, str):
            raise HyQuantError(f"{at}: 'profile' must be a string")
        profile = load_profile(profile_name, calibration_profiles_dir())
        # A profile owns the data; these keys would silently contradict it.
        for key in ("dataset", "path", "prompt", "pairs"):
            if key in calibration_raw:
                raise HyQuantError(
                    f"{at}: {key!r} cannot be combined with profile {profile_name!r} "
                    f"(the profile defines it); override only num_samples/max_seq_length/split"
                )

    pairs: tuple[PairSpec, ...] = ()
    pairs_raw = calibration_raw.get("pairs") or []
    if not isinstance(pairs_raw, list):
        raise HyQuantError(f"{at}: [[pairs]] must be an array of tables")
    for index, pair_raw in enumerate(pairs_raw):
        if not isinstance(pair_raw, dict):
            raise HyQuantError(f"{at}: [[pairs]] entry {index} must be a table")
        unknown_pair = set(pair_raw) - {"config", "bidirectional"}
        if unknown_pair:
            raise HyQuantError(f"{at}: [[pairs]] entry {index} has unknown key(s) {sorted(unknown_pair)}")
        config = pair_raw.get("config")
        if not isinstance(config, str) or "-" not in config:
            raise HyQuantError(f"{at}: [[pairs]] entry {index} needs config = 'src-tgt'")
        pairs.append(PairSpec(config=config, bidirectional=bool(pair_raw.get("bidirectional", True))))
    if profile is not None:
        pairs = profile.pairs

    dataset = calibration_raw.get("dataset") or (profile.dataset if profile else None)
    path = calibration_raw.get("path")
    prompt = calibration_raw.get("prompt") or (profile.prompt if profile else None)

    if path and (dataset or pairs):
        raise HyQuantError(f"{at}: 'path' cannot be combined with 'dataset' or [[pairs]]")
    if not path and not dataset:
        raise HyQuantError(f"{at}: set 'dataset', 'path', or 'profile'")

    if pairs and not prompt:
        raise HyQuantError(f"{at}: [[pairs]] requires a 'prompt' with {{source_text}} and {{target_lang}}")
    if prompt is not None and ("{source_text}" not in prompt or "{target_lang}" not in prompt):
        raise HyQuantError(f"{at}: 'prompt' must contain both {{source_text}} and {{target_lang}}")
    if prompt is not None and not pairs:
        raise HyQuantError(f"{at}: 'prompt' only applies together with [[pairs]]")

    default_samples = profile.num_samples if profile else 256
    default_seq = profile.max_seq_length if profile else 2048
    default_concat = profile.concatenate_data if profile else False

    calibration = CalibrationSpec(
        dataset=dataset,
        path=path,
        split=calibration_raw.get("split", profile.split if profile else "train_sft"),
        text_column=calibration_raw.get("text_column", "text"),
        num_samples=_int(calibration_raw, "num_samples", at, default_samples),
        max_seq_length=_int(calibration_raw, "max_seq_length", at, default_seq),
        concatenate_data=_bool(calibration_raw, "concatenate_data", at, default_concat),
        prompt=prompt,
        pairs=pairs,
        profile=profile.name if profile else None,
    )
    if calibration.path:
        resolved = (project_root() / calibration.path).resolve()
        if not resolved.is_file():
            raise HyQuantError(f"{at}: path {calibration.path!r} does not exist ({resolved})")
    return calibration


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #
def load_recipe(entry_dir: Path) -> Recipe:
    """Parse and validate one catalog entry (``<slug>/recipe.toml``)."""
    entry_dir = Path(entry_dir).resolve()
    if entry_dir.name != entry_dir.name.lower() or not _SLUG.match(entry_dir.name):
        raise HyQuantError(
            f"{entry_dir.name}: catalog directory names must be lowercase slugs matching {_SLUG.pattern}"
        )
    path = entry_dir / RECIPE_FILENAME
    try:
        raw = tomllib.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise HyQuantError(f"recipe not found: {path}") from None
    except tomllib.TOMLDecodeError as exc:
        raise HyQuantError(f"{path}: invalid TOML: {exc}") from None

    where = f"{entry_dir.name}/{RECIPE_FILENAME}"
    _check_keys(raw, {"schemes", "model", "calibration", "quant", "cards"}, where)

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

    calibration = _parse_calibration(raw, where)

    quant_raw = _table(raw, "quant", where)
    _check_keys(
        quant_raw,
        {"ignore", "pipeline", "moe_calibrate_all_experts", "min_tokens_per_module", "gptq"},
        f"{where} [quant]",
    )
    pipeline = quant_raw.get("pipeline")
    if pipeline is not None and pipeline not in _PIPELINES:
        raise HyQuantError(f"{where} [quant]: 'pipeline' must be one of {list(_PIPELINES)}")

    gptq_raw = _table(quant_raw, "gptq", f"{where} [quant]")
    _check_keys(gptq_raw, {"block_size", "dampening_frac", "actorder"}, f"{where} [quant.gptq]")
    gptq = GptqSpec(
        block_size=_int(gptq_raw, "block_size", f"{where} [quant.gptq]", 128),
        dampening_frac=float(gptq_raw.get("dampening_frac", 0.01)),
        actorder=_choice(gptq_raw, "actorder", f"{where} [quant.gptq]", "static", _ACTORDER),
    )

    quant = QuantSpec(
        ignore=_str_list(quant_raw, "ignore", f"{where} [quant]"),
        pipeline=pipeline,
        moe_calibrate_all_experts=_bool(quant_raw, "moe_calibrate_all_experts", f"{where} [quant]", False),
        min_tokens_per_module=quant_raw.get("min_tokens_per_module"),
        gptq=gptq,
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
        template = card_raw.get("template", f"{scheme.name}.md")
        template_path = (entry_dir / template).resolve()
        if entry_dir not in template_path.parents:
            raise HyQuantError(f"{card_where}: 'template' must stay inside {entry_dir}")
        cards[scheme.name] = CardSpec(
            repo=_required_str(card_raw, "repo", card_where),
            template=template,
            author=card_raw.get("author", "afanasjev"),
            tags=_str_list(card_raw, "tags", card_where),
            private=_bool(card_raw, "private", card_where, False),
        )

    return Recipe(
        slug=entry_dir.name,
        entry_dir=entry_dir,
        model=model,
        calibration=calibration,
        quant=quant,
        schemes=schemes,
        cards=cards,
    )


def load_recipes(directory: Path | None = None) -> list[Recipe]:
    """Load every catalog entry, sorted by slug."""
    directory = Path(directory) if directory is not None else catalog_dir()
    if not directory.is_dir():
        raise HyQuantError(f"catalog directory not found: {directory}")
    entries = sorted(path.parent for path in directory.glob(f"*/{RECIPE_FILENAME}"))
    if not entries:
        raise HyQuantError(f"no <slug>/{RECIPE_FILENAME} entries in {directory}")
    return [load_recipe(entry) for entry in entries]


def find_recipe(slug: str, directory: Path | None = None) -> Recipe:
    """Look a model up by slug, by catalog directory, or by a recipe.toml path."""
    candidate = Path(slug)
    if candidate.is_file() and candidate.name == RECIPE_FILENAME:
        return load_recipe(candidate.parent)
    if candidate.is_dir() and (candidate / RECIPE_FILENAME).is_file():
        return load_recipe(candidate)

    recipes = load_recipes(directory)
    for recipe in recipes:
        if recipe.slug == slug:
            return recipe
    known = ", ".join(recipe.slug for recipe in recipes)
    raise HyQuantError(f"unknown model {slug!r}; available: {known}")


def describe_schemes() -> str:
    return ", ".join(scheme.name for scheme in SCHEMES)


def card_template_path(recipe: Recipe, scheme: Scheme) -> Path:
    """Resolve this entry's card template for ``scheme``."""
    card = recipe.card_for(scheme)
    if card is None:
        raise HyQuantError(
            f"{recipe.slug}: no [cards.{scheme.name}] section, so there is no model card to render. "
            f"Add it plus a {scheme.name}.md template to {recipe.entry_dir}"
        )
    return recipe.entry_dir / card.template
