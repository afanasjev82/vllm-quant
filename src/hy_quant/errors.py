"""Error types shared across the package."""

from __future__ import annotations


class HyQuantError(RuntimeError):
    """A user-facing failure: bad recipe, unsupported hardware, missing inputs."""
