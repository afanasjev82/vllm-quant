"""Filesystem locations of the project data directories.

The project is normally installed in editable mode, so ``src/vllm_quant/..`` is the
checkout root and ``catalog/`` and ``models/`` sit next to it. Every location can
be redirected with an environment variable, which keeps the CLI usable when it is
installed as a plain (non-editable) wheel.
"""

from __future__ import annotations

import os
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = PACKAGE_DIR.parents[1]


def _from_env(var: str, default: Path) -> Path:
    value = os.environ.get(var)
    return Path(value).expanduser().resolve() if value else default


def catalog_dir() -> Path:
    """The model catalog: one ``<slug>/`` directory per base model."""
    return _from_env("VLLM_QUANT_CATALOG", PROJECT_ROOT / "catalog")


def calibration_profiles_dir() -> Path:
    """Reusable calibration profiles referenced by ``[calibration] profile = ...``."""
    return _from_env("VLLM_QUANT_CALIBRATION", PROJECT_ROOT / "calibration" / "profiles")


def default_models_dir() -> Path:
    """Default destination for converted checkpoints (git-ignored)."""
    return _from_env("VLLM_QUANT_MODELS", PROJECT_ROOT / "models")


def project_root() -> Path:
    """Root used to resolve relative paths mentioned in recipes."""
    return PROJECT_ROOT
