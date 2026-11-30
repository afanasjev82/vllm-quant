"""Minimal ``.env`` support.

Deliberately dependency-free: the project only ever needs plain ``KEY=VALUE``
lines, and pulling in python-dotenv to parse them would be more moving parts than
the feature is worth.

Precedence rule: variables that are already set in the environment always win, so
``HF_TOKEN=... vllm-quant upload`` overrides the file. Nothing is exported to child
processes.
"""

from __future__ import annotations

import os
from pathlib import Path

from .paths import PROJECT_ROOT


def default_env_file() -> Path:
    return PROJECT_ROOT / ".env"


def parse_dotenv(text: str) -> dict[str, str]:
    """Parse ``KEY=VALUE`` lines, ignoring blanks, comments and malformed lines."""
    values: dict[str, str] = {}
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].lstrip()
        key, sep, value = line.partition("=")
        if not sep:
            continue
        key = key.strip()
        if not key.isidentifier():
            continue
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
            value = value[1:-1]
        else:
            value = value.split(" #", 1)[0].rstrip()
        values[key] = value
    return values


def load_dotenv(path: Path | None = None) -> dict[str, str]:
    """Load ``path`` (default: ``<project>/.env``) into ``os.environ``.

    Returns the keys that were actually applied. A missing file is not an error:
    ``.env`` is optional, and CI normally injects the same values directly.
    """
    path = Path(path) if path is not None else default_env_file()
    try:
        text = path.read_text(encoding="utf-8")
    except (FileNotFoundError, IsADirectoryError):
        return {}

    applied: dict[str, str] = {}
    for key, value in parse_dotenv(text).items():
        if value and key not in os.environ:
            os.environ[key] = value
            applied[key] = value
    return applied


def redact(secret: str | None) -> str:
    """Render a secret for logs: enough to recognise it, not enough to use it."""
    if not secret:
        return "none"
    if len(secret) <= 8:
        return "*" * len(secret)
    return f"{secret[:4]}…{secret[-4:]} ({len(secret)} chars)"
