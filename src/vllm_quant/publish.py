"""Publishing converted checkpoints to the Hugging Face Hub.

Uses ``huggingface_hub`` directly instead of shelling out to the ``hf`` CLI: the
token comes from the same ``.env`` the rest of the project reads, the repo id
defaults to the one in the recipe's card section, and a missing or read-only token
produces one clear message instead of a subprocess traceback.

Re-publishing is cheap: the remote file list is compared with the local one and
the upload is skipped when every file already matches (``--force`` overrides).
"""

from __future__ import annotations

import fnmatch
import hashlib
import os
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from . import cards
from .env import redact
from .errors import VllmQuantError
from .quantize import calibration_is_current, looks_converted
from .recipes import Recipe
from .report import Reporter, format_bytes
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
    unchanged: bool = False
    files: int = 0
    bytes: int = 0
    commit_url: str | None = None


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
        raise VllmQuantError(
            f"{recipe.slug}: no [cards.{scheme.name}] section, so there is no default repository; "
            f"pass --repo <namespace>/<name>"
        )
    explicit = explicit.strip().rstrip("/")
    if namespace:
        explicit = f"{namespace}/{explicit.split('/')[-1]}"
    if explicit.count("/") != 1 or not all(explicit.split("/")):
        raise VllmQuantError(f"invalid repository id {explicit!r}; expected 'namespace/name'")
    return explicit


def uploadable_files(directory: Path) -> list[Path]:
    """Local files that would be pushed, with ``IGNORE_PATTERNS`` applied."""
    files = []
    for path in sorted(directory.rglob("*")):
        if not path.is_file():
            continue
        relative = path.relative_to(directory).as_posix()
        if any(fnmatch.fnmatch(relative, pattern) or fnmatch.fnmatch(relative, f"*/{pattern}") for pattern in IGNORE_PATTERNS):
            continue
        files.append(path)
    return files


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


HUB_MANAGED = (".gitattributes",)
"""Files the Hub adds itself; they are not part of the conversion output."""


def _remote_entries(api, repo_id: str, revision: str | None) -> dict[str, tuple[int, str | None]] | None:
    """Remote ``{path: (size, sha256)}`` (sha256 is ``None`` for non-LFS files).

    Returns ``None`` when the repository does not exist yet.

    LFS entries are compared by content hash, not size: a re-quantization rewrites
    every tensor while keeping the shapes, so an output that changed completely
    still has byte-identical file sizes. Comparing sizes would report "unchanged"
    and silently leave the previous weights on the Hub. Small non-LFS files
    (config, tokenizer, README) have no hash in the tree listing, so they fall
    back to a size comparison.
    """
    from huggingface_hub.errors import RepositoryNotFoundError

    try:
        # list_repo_tree is a generator: the 404 for a repository that does not exist yet is raised
        # by the first page fetch, so the listing has to be consumed inside the try.
        items = list(api.list_repo_tree(repo_id, repo_type="model", recursive=True, expand=True, revision=revision))
    except RepositoryNotFoundError:
        return None
    entries: dict[str, tuple[int, str | None]] = {}
    for item in items:
        if not hasattr(item, "size") or item.path in HUB_MANAGED:
            continue
        lfs = getattr(item, "lfs", None)
        entries[item.path] = (item.size, getattr(lfs, "sha256", None) if lfs is not None else None)
    return entries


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
    force: bool = False,
    dry_run: bool = False,
    reporter: Reporter | None = None,
) -> PublishResult:
    """Upload one converted checkpoint folder to the Hub."""
    reporter = reporter or Reporter()
    output_dir = recipe.output_dir(scheme, models_root)
    repo_id = resolve_repo_id(recipe, scheme, repo, namespace)
    card = recipe.card_for(scheme)
    is_private = private if private is not None else bool(card and card.private)
    url = f"https://huggingface.co/{repo_id}"

    if create_pr and revision not in (None, "main"):
        # huggingface_hub refuses this combination only at push time, after the hashing and create_repo.
        raise VllmQuantError("--create-pr always targets the default branch; drop --revision")
    if not output_dir.is_dir():
        raise VllmQuantError(f"{output_dir} does not exist; run `vllm-quant convert {recipe.slug} -s {scheme.name}` first")
    if not looks_converted(output_dir):
        raise VllmQuantError(f"{output_dir} has no model.safetensors; it is not a finished conversion")

    readme = output_dir / "README.md"
    if not readme.is_file() and card is not None and not dry_run:
        # The card is rendered from the recipe, so it is only truthful for weights
        # that were calibrated the way the recipe says now.
        if not calibration_is_current(recipe, output_dir):
            raise VllmQuantError(
                f"{output_dir.name} has no README.md and its weights do not match the current calibration "
                f"recipe, so a card cannot be rendered for it; run `vllm-quant convert {recipe.slug} "
                f"-s {scheme.name} --force` first"
            )
        cards.write_card(recipe, scheme, readme, models_root=models_root)

    files = uploadable_files(output_dir)
    if not files:
        raise VllmQuantError(f"{output_dir} is empty")
    total_bytes = sum(path.stat().st_size for path in files)
    local: dict[str, Path] = {path.relative_to(output_dir).as_posix(): path for path in files}

    reporter.rule(f"{recipe.slug} · {scheme.name} · upload")
    reporter.kv(
        [
            ("repo", f"{repo_id}  ({'private' if is_private else 'public'})"),
            ("local", f"{output_dir.name}  ({len(files)} files · {format_bytes(total_bytes)})"),
            ("revision", revision or "main"),
        ]
    )

    resolved = resolve_token(token)
    if dry_run:
        reporter.line()
        reporter.step("token", redact(token if token is not None else resolved), tag_color="\033[36m")
        reporter.step("cli", _hf_cli_equivalent(repo_id, output_dir, is_private), tag_color="\033[36m")
        return PublishResult(
            recipe.slug, scheme.name, repo_id, url, dry_run=True, files=len(files), bytes=total_bytes
        )

    if not resolved:
        raise VllmQuantError(
            "no Hugging Face token found. Create a write token at "
            "https://huggingface.co/settings/tokens, then either:\n"
            "  cp .env.example .env    # and put it in HF_TOKEN=...\n"
            "  or export HF_TOKEN=hf_... before running `vllm-quant upload`"
        )

    from huggingface_hub import HfApi
    from huggingface_hub.errors import HfHubHTTPError, RevisionNotFoundError

    api = HfApi(token=resolved)
    try:
        identity = api.whoami()
    except HfHubHTTPError as exc:
        raise VllmQuantError(f"the Hugging Face token was rejected: {exc}") from exc
    reporter.step("auth", identity.get("name", "unknown"), f"token {redact(resolved)}", "\033[36m")

    try:
        remote = _remote_entries(api, repo_id, revision)
    except RevisionNotFoundError as exc:
        raise VllmQuantError(
            f"{repo_id} has no branch {revision!r}; create it on the Hub first, or drop --revision to push to main"
        ) from exc
    except HfHubHTTPError as exc:
        raise VllmQuantError(f"could not list {repo_id} on the Hub: {exc}") from exc

    def differs(path: str) -> bool:
        remote_size, remote_hash = remote[path]  # caller checked the path exists
        file = local[path]
        if remote_hash is not None:
            return remote_hash != _sha256(file)
        return remote_size != file.stat().st_size

    unchanged = remote is not None and remote.keys() == local.keys() and not any(differs(p) for p in local)
    if unchanged and not force:
        reporter.line()
        reporter.done(
            f"{repo_id} already matches {output_dir.name} - nothing to upload",
            [("keep", f"vllm-quant upload {recipe.slug} -s {scheme.name} --force  (re-upload anyway)")],
        )
        return PublishResult(
            recipe.slug,
            scheme.name,
            repo_id,
            url,
            unchanged=True,
            files=len(files),
            bytes=total_bytes,
        )

    if remote is None:
        reporter.step("repo", "does not exist yet, creating it", tag_color="\033[33m")
    else:
        added = sorted(set(local) - set(remote))
        removed = sorted(set(remote) - set(local))
        modified = sorted(path for path in set(local) & set(remote) if differs(path))
        summary = f"{len(added)} new, {len(modified)} modified, {len(removed)} removed"
        detail = ", ".join((added + modified + removed)[:3])
        reporter.step("diff", summary, detail, "\033[33m")

    reporter.step("push", f"{len(files)} files · {format_bytes(total_bytes)}", "", "\033[35m")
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
        raise VllmQuantError(f"upload to {repo_id} failed: {exc}") from exc

    commit_url = getattr(commit, "commit_url", None)
    extra = [("commit", commit_url or "(no new commit)")]
    if is_private:
        extra.append(("note", "repository is private; flip it in the Hub settings to publish"))
    reporter.line()
    reporter.done(f"{repo_id} · {format_bytes(total_bytes)} · {len(files)} files", extra)

    return PublishResult(
        recipe.slug,
        scheme.name,
        repo_id,
        url,
        files=len(files),
        bytes=total_bytes,
        commit_url=commit_url,
    )
