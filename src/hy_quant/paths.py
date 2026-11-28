"""Filesystem locations of the project data directories.

The project is normally installed in editable mode, so ``src/hy_quant/..`` is the
checkout root and ``recipes/``, ``cards/`` and ``models/`` sit next to it. Every
location can be redirected with an environment variable, which keeps the CLI
usable when it is installed as a plain (non-editable) wheel.
"""

from __future__ import annotations

import os
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = PACKAGE_DIR.parents[1]


def _from_env(var: str, default: Path) -> Path:
    value = os.environ.get(var)
    return Path(value).expanduser().resolve() if value else default


def recipes_dir() -> Path:
    """Directory holding one ``<slug>.toml`` recipe per base model."""
    return _from_env("HY_QUANT_RECIPES", PROJECT_ROOT / "recipes")


def cards_dir() -> Path:
    """Directory holding one ``<slug>-<scheme>.md`` model-card template per output."""
    return _from_env("HY_QUANT_CARDS", PROJECT_ROOT / "cards")


def default_models_dir() -> Path:
    """Default destination for converted checkpoints (git-ignored)."""
    return _from_env("HY_QUANT_MODELS", PROJECT_ROOT / "models")
