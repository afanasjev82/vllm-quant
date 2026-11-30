"""THROWAWAY spike: Haru-4B -> W4A16 (data-free RTN) in Haru's own checkpoint layout.

Run with the vllm-quant venv (llm-compressor 0.15.0, transformers 5.21.0):
    python prep_w4a16.py <haru snapshot dir> <work dir>

1. extract: lm.* -> a plain Qwen3_5ForCausalLM checkpoint (model.* keys, tied lm_head)
2. quantize: QuantizationModifier(W4A16, group 128), no calibration data
3. repack: model.* -> lm.*, add the untouched audio tensors, config.json + quantization_config
"""

from __future__ import annotations

import inspect
import json
import shutil
import sys
import time
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

src, work = Path(sys.argv[1]), Path(sys.argv[2])
extract_dir, quant_dir, out_dir = work / "lm-bf16", work / "lm-w4a16", work / "Haru-4B-W4A16"
IGNORE = [
    "lm_head",
    r"re:.*linear_attn\.in_proj_[ba]$",  # 32 outputs each, fused to 64 in vLLM
    # 4-bit RTN sensitivity on text (perplexity 10.98 bf16): all layers 105, without these two 9.76
    r"re:^model\.layers\.0\.linear_attn\.",
    r"re:^model\.layers\.31\.",
]
t0 = time.monotonic()


def log(msg: str) -> None:
    print(f"[{time.monotonic() - t0:7.1f}s] {msg}", flush=True)


haru_config = json.loads((src / "config.json").read_text())

# ---------------------------------------------------------------- 1. extract
from transformers import AutoModelForCausalLM, Qwen3_5TextConfig  # noqa: E402

accepted = inspect.signature(Qwen3_5TextConfig.__init__).parameters
lm_cfg = Qwen3_5TextConfig(**{k: v for k, v in haru_config["lm"].items() if k in accepted})
lm_cfg.architectures = ["Qwen3_5ForCausalLM"]
dropped = sorted(k for k in haru_config["lm"] if k not in accepted)
log(f"lm config keys not accepted by Qwen3_5TextConfig: {dropped}")

extract_dir.mkdir(parents=True, exist_ok=True)
lm_tensors, other_keys = {}, []
with safe_open(str(src / "model.safetensors"), "pt") as f:
    for key in f.keys():
        if key.startswith("lm."):
            lm_tensors["model." + key[3:]] = f.get_tensor(key)
        else:
            other_keys.append(key)
log(f"lm tensors: {len(lm_tensors)}; other tensors: {len(other_keys)} "
    f"(prefixes {sorted({k.split('.')[0] for k in other_keys})})")
save_file(lm_tensors, str(extract_dir / "model.safetensors"), metadata={"format": "pt"})
del lm_tensors
lm_cfg.save_pretrained(extract_dir)
for name in ("tokenizer.json", "tokenizer_config.json"):
    (extract_dir / name).unlink(missing_ok=True)
    shutil.copy(src / name, extract_dir / name)

model = AutoModelForCausalLM.from_pretrained(extract_dir, dtype=torch.bfloat16, output_loading_info=False)
log(f"loaded {type(model).__name__}; tied lm_head: {model.lm_head.weight is model.model.embed_tokens.weight}")

# Reference logits for a sanity check after quantization (text-only input).
probe = torch.tensor([[248045, 9707, 11, 1246, 525, 498, 30]])  # arbitrary token ids
with torch.no_grad():
    ref_logits = model(probe).logits.float()

# ---------------------------------------------------------------- 2. quantize
from llmcompressor import oneshot  # noqa: E402
from llmcompressor.modifiers.quantization import QuantizationModifier  # noqa: E402

oneshot(
    model=model,
    recipe=QuantizationModifier(targets="Linear", scheme="W4A16", ignore=IGNORE),
    output_dir=str(quant_dir),
)
log("quantized and saved")
with torch.no_grad():
    q_logits = model(probe).logits.float()
agree = (q_logits.argmax(-1) == ref_logits.argmax(-1)).float().mean().item()
cos = torch.nn.functional.cosine_similarity(q_logits.flatten(), ref_logits.flatten(), dim=0).item()
log(f"text probe vs bf16: top-1 agreement {agree:.2f}, logits cosine {cos:.4f}")
del model

# ---------------------------------------------------------------- 3. repack
out_dir.mkdir(parents=True, exist_ok=True)
packed: dict[str, torch.Tensor] = {}
for shard in sorted(quant_dir.glob("*.safetensors")):
    with safe_open(str(shard), "pt") as f:
        for key in f.keys():
            if key.startswith("lm_head."):
                continue  # tied to the embedding in Haru
            assert key.startswith("model."), key
            packed["lm." + key[len("model."):]] = f.get_tensor(key)
with safe_open(str(src / "model.safetensors"), "pt") as f:
    for key in other_keys:
        packed[key] = f.get_tensor(key)
save_file(packed, str(out_dir / "model.safetensors"), metadata={"format": "pt"})

quant_cfg = json.loads((quant_dir / "config.json").read_text())["quantization_config"]
out_cfg = dict(haru_config)
out_cfg["quantization_config"] = quant_cfg
(out_dir / "config.json").write_text(json.dumps(out_cfg, indent=2) + "\n")
for name in ("tokenizer.json", "tokenizer_config.json"):
    (out_dir / name).unlink(missing_ok=True)
    shutil.copy(src / name, out_dir / name)

kinds: dict[str, int] = {}
for key in packed:
    kinds[key.rsplit(".", 1)[-1]] = kinds.get(key.rsplit(".", 1)[-1], 0) + 1
size = (out_dir / "model.safetensors").stat().st_size
log(f"repacked: {len(packed)} tensors, {size / 2**30:.2f} GiB; suffixes {kinds}")
log(f"quantization_config ignore: {quant_cfg.get('ignore')}")
log(f"quantization_config groups: {json.dumps(quant_cfg.get('config_groups'))[:400]}")
