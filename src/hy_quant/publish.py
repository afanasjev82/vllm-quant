"""Publishing converted checkpoints to the Hugging Face Hub.

Uses ``huggingface_hub`` directly instead of shelling out to the ``hf`` CLI: the
token comes from the same ``.env`` the rest of the project reads, the repo id
defaults to the one in the recipe's card section, and a missing or read-only token
produces one clear message instead of a subprocess traceback.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from . import cards
from .env import redact
from .errors import HyQuantError
from .quantize import looks_converted
from .recipes import Recipe
from .schemes import Scheme

Progress = Callable[[str], None]

TOKEN_VARS = ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN")
"""Checked in order. ``HF_TOKEN`` is what the ``hf`` CLI and the docs use."""

IGNORE_PATTERNS = (
    ".git*",
    "*.tmp",
    "*.lock.tmp",
    "offload_folder/*",
    ".offload*",
    "__pycache__/*",
)


@dataclass
class PublishResult:
    slug: str
    scheme: str
    repo_id: str
    url: str
    dry_run: bool = False
    files: int = 0
    bytes: int = 0


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def resolve_token(explicit: str | None = None) -> str | None:
    """Token from the argument, the environment, or a previous ``hf login``."""
    for candidate in (explicit, *(os.environ.get(name) for name in TOKEN_VARS)):
        if candidate:
            return candidate.strip()

    try:
        from huggingface_hub import get_token
    except ImportError:  # pragma: no cover - huggingface_hub is a hard dependency
        return None
    return get_token()


def resolve_repo_id(recipe: Recipe, scheme: Scheme, repo: str | None, namespace: str | None) -> str:
    """Repo id from ``--repo``, else the recipe's card section, with optional namespace rewrite."""
    card = recipe.card_for(scheme)
    explicit = repo or (card.repo if card else None)
    if not explicit:
        raise HyQuantError(
            f"{recipe.path.name}: no [cards.{scheme.name}] section, so there is no default repository; "
            f"pass --repo <namespace>/<name>"
        )
    explicit = explicit.strip().rstrip("/")
    if namespace:
        explicit = f"{namespace}/{explicit.split('/')[-1]}"
    if explicit.count("/") != 1 or not all(explicit.split("/")):
        raise HyQuantError(f"invalid repository id {explicit!r}; expected 'namespace/name'")
    return explicit


def _inventory(directory: Path) -> tuple[list[Path], int]:
    files = [path for path in sorted(directory.rglob("*")) if path.is_file()]
    return files, sum(path.stat().st_size for path in files)


def _human(size: int) -> str:
    value = float(size)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if value < 1024 or unit == "TiB":
            return f"{value:.1f} {unit}"
        value /= 1024
    return f"{value:.1f} TiB"  # pragma: no cover


def _hf_cli_equivalent(repo_id: str, directory: Path, private: bool) -> str:
    flag = " --private" if private else ""
    return f"hf upload {repo_id} {directory} --repo-type model{flag}"


# --------------------------------------------------------------------------- #
# Publish
# --------------------------------------------------------------------------- #
def publish(
    recipe: Recipe,
    scheme: Scheme,
    *,
    models_root: Path,
    repo: str | None = None,
    namespace: str | None = None,
    private: bool | None = None,
    revision: str | None = None,
    commit_message: str | None = None,
    create_pr: bool = False,
    token: str | None = None,
    dry_run: bool = False,
    cards_root: Path | None = None,
    progress: Progress = print,
) -> PublishResult:
    """Upload one converted checkpoint folder to the Hub."""
    output_dir = recipe.output_dir(scheme, models_root)
    repo_id = resolve_repo_id(recipe, scheme, repo, namespace)
    is_private = private if private is not None else bool(recipe.card_for(scheme) and recipe.card_for(scheme).private)
    url = f"https://huggingface.co/{repo_id}"

    if not output_dir.is_dir():
        raise HyQuantError(f"{output_dir} does not exist; run `hy-quant convert {recipe.slug} -s {scheme.name}` first")
    if not looks_converted(output_dir):
        raise HyQuantError(f"{output_dir} has no model.safetensors; it is not a finished conversion")

    readme = output_dir / "README.md"
    if not readme.is_file() and recipe.card_for(scheme) is not None:
        cards.write_card(recipe, scheme, readme, models_root=models_root, cards_root=cards_root)
        progress(f"card  rendered {readme.name} from the template")

    files, total_bytes = _inventory(output_dir)
    if not files:
        raise HyQuantError(f"{output_dir} is empty")

    hint = _hf_cli_equivalent(repo_id, output_dir, is_private)
    if dry_run:
        progress(f"plan  {output_dir.name} -> {repo_id} ({'private' if is_private else 'public'})")
        progress(f"      files   {len(files)} ({_human(total_bytes)})")
        progress(f"      token   {redact(token if token is not None else resolve_token())}")
        progress(f"      cli     {hint}")
        return PublishResult(recipe.slug, scheme.name, repo_id, url, dry_run=True, files=len(files), bytes=total_bytes)

    resolved = resolve_token(token)
    if not resolved:
        raise HyQuantError(
            "no Hugging Face token found. Create a write token at "
            "https://huggingface.co/settings/tokens, then either:\n"
            "  cp .env.example .env    # and put it in HF_TOKEN=...\n"
            "  or export HF_TOKEN=hf_... before running `hy-quant upload`"
        )

    from huggingface_hub import HfApi
    from huggingface_hub.errors import HfHubHTTPError

    api = HfApi(token=resolved)
    try:
        identity = api.whoami()
    except HfHubHTTPError as exc:
        raise HyQuantError(f"the Hugging Face token was rejected: {exc}") from exc

    progress(f"auth  {identity.get('name', 'unknown')} (token {redact(resolved)})")
    progress(f"push  {output_dir.name} -> {repo_id} ({len(files)} files, {_human(total_bytes)})")

    try:
        api.create_repo(repo_id, repo_type="model", private=is_private, exist_ok=True, token=resolved)
        commit = api.upload_folder(
            repo_id=repo_id,
            folder_path=str(output_dir),
            repo_type="model",
            revision=revision,
            commit_message=commit_message or f"Upload {output_dir.name} ({scheme.scheme_id})",
            ignore_patterns=list(IGNORE_PATTERNS),
            create_pr=create_pr,
            token=resolved,
        )
    except HfHubHTTPError as exc:
        raise HyQuantError(f"upload to {repo_id} failed: {exc}") from exc

    commit_url = getattr(commit, "commit_url", None)
    progress(f"done  {url}")
    if commit_url:
        progress(f"      commit {commit_url}")
    if is_private:
        progress("      note   the repository is private; flip it in the Hub settings to publish")

    return PublishResult(recipe.slug, scheme.name, repo_id, url, files=len(files), bytes=total_bytes)
