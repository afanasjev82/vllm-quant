"""Upload the two Haru builds to the Hub and verify the remote files against the local ones.

    .venv/bin/python experiments/haru-4b/upload.py   (from the vllm-quant root; token from .env)
"""

import hashlib
import os
from pathlib import Path

from huggingface_hub import HfApi

from vllm_quant import env
from vllm_quant.publish import resolve_token

HARU_DIR = Path(os.environ.get("HARU_DIR", Path(__file__).resolve().parents[2] / "models" / "haru-4b"))
S = HARU_DIR / "work"
BUILDS = {
    "afanasjev/Haru-4B-W8A16-Marlin": S / "Haru-4B-W8A16",
    "afanasjev/Haru-4B-W4A16-Marlin": S / "Haru-4B-GPTQ-SAFE-G128",
}
FILES = ["model.safetensors", "config.json", "tokenizer.json", "tokenizer_config.json", "README.md", "LICENSE", "NOTICE"]

env.load_dotenv()
api = HfApi(token=resolve_token())
print("auth as", api.whoami()["name"])


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


for repo, folder in BUILDS.items():
    missing = [f for f in FILES if not (folder / f).is_file()]
    assert not missing, (folder, missing)
    api.create_repo(repo, repo_type="model", private=False, exist_ok=True)
    commit = api.upload_folder(repo_id=repo, folder_path=str(folder), allow_patterns=FILES, repo_type="model",
                               commit_message=f"Upload {folder.name}: Haru-4B with quantized language model")
    print(repo, "commit", commit.oid)
    remote = {e.path: e for e in api.list_repo_tree(repo, recursive=True, expand=True) if hasattr(e, "size")}
    for name in FILES:
        local = folder / name
        e = remote.get(name)
        if e is None:
            print("  MISSING on Hub:", name)
        elif e.lfs is not None:
            ok = e.lfs.sha256 == sha256(local)
            print(f"  {name}: LFS sha256 {'matches' if ok else 'DIFFERS'} ({e.size} bytes)")
        else:
            ok = e.size == local.stat().st_size
            print(f"  {name}: size {'matches' if ok else 'DIFFERS'} ({e.size} bytes)")
    info = api.model_info(repo)
    print("  private:", info.private, "| sha:", info.sha)
