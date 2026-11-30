"""THROWAWAY spike: AWQ (+ RTN or + GPTQ) W4A16 of Haru's language model on captured duplex inputs.

    variant: awq-rtn | awq-gptq  (both use the "safe" ignore list)

    python gptq.py <haru snapshot dir> <work dir> <capture dir> <variant> [group size]

variant: all  - every backbone Linear (except in_proj_b / in_proj_a)
         mlp  - MLP projections only
         safe - all, but layer 0 linear attention and layer 31 stay bf16
Calibration: every captured session except index 7 (held out for gate.py), as
``inputs_embeds`` sequences. Writes <work>/lm-gptq-<variant>-g<group> and
<work>/Haru-4B-GPTQ-<variant>-g<group> (Haru layout, quantization_config at the top).
"""

from __future__ import annotations

import json
import shutil
import sys
import time
from pathlib import Path

import torch
from datasets import Dataset
from safetensors import safe_open
from safetensors.torch import save_file
from transformers import AutoModelForCausalLM

snapshot, work, capture, variant = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4]
group = int(sys.argv[5]) if len(sys.argv) > 5 else 128
HELD_OUT = 7
name = f"{variant}-g{group}"
quant_dir, out_dir = work / f"lm-{name}", work / f"Haru-4B-{name.upper()}"
t0 = time.monotonic()


def log(msg: str) -> None:
    print(f"[{time.monotonic() - t0:7.1f}s] {msg}", flush=True)


BASE_IGNORE = ["lm_head", r"re:.*linear_attn\.in_proj_[ba]$"]
if variant not in ("awq-rtn", "awq-gptq"):
    raise SystemExit(f"unknown variant {variant}")
targets, ignore = ["Linear"], BASE_IGNORE + [r"re:^model\.layers\.0\.linear_attn\.", r"re:^model\.layers\.31\."]

sessions = sorted(p for p in capture.glob("*.pt") if not p.stem.endswith(f"-{HELD_OUT}"))
embeds = [torch.load(p)["embeds"] for p in sessions]
log(f"calibration: {len(embeds)} sessions, {sum(e.shape[0] for e in embeds)} positions, "
    f"max length {max(e.shape[0] for e in embeds)}")
ds = Dataset.from_dict({
    "inputs_embeds": [e.float().numpy() for e in embeds],
    "attention_mask": [[1] * e.shape[0] for e in embeds],
})

# fp32 model: the dataset can only carry float32 embeddings (Arrow has no bfloat16)
model = AutoModelForCausalLM.from_pretrained(work / "lm-bf16", dtype=torch.float32, device_map="cuda")

from llmcompressor import oneshot  # noqa: E402
from llmcompressor.modifiers.quantization import GPTQModifier, QuantizationModifier  # noqa: E402
from llmcompressor.modifiers.transform.awq import AWQModifier  # noqa: E402

groups = {"group_0": {"targets": targets, "weights": {
    "num_bits": 4, "type": "int", "symmetric": True, "strategy": "group", "group_size": group}}}
quantizer = (QuantizationModifier(config_groups=groups, ignore=ignore) if variant == "awq-rtn" else
             GPTQModifier(config_groups={"group_0": {"targets": targets, "weights": {
                 **groups["group_0"]["weights"], "actorder": "static"}}}, ignore=ignore, block_size=128, dampening_frac=0.01))
recipe = [AWQModifier(duo_scaling="both"), quantizer]
oneshot(model=model, dataset=ds, recipe=recipe, max_seq_length=max(e.shape[0] for e in embeds),
        num_calibration_samples=len(embeds), output_dir=str(quant_dir), pipeline="sequential")
log("GPTQ done and saved")

# Make the saved text checkpoint bfloat16 like the original, for gate.py and the repack.
for shard in sorted(quant_dir.glob("*.safetensors")):
    with safe_open(str(shard), "pt") as f:
        tensors = {k: (t.to(torch.bfloat16) if t.is_floating_point() else t)
                   for k in f.keys() for t in [f.get_tensor(k)]}
    save_file(tensors, str(shard), metadata={"format": "pt"})
cfg_path = quant_dir / "config.json"
cfg = json.loads(cfg_path.read_text())
cfg["dtype"] = "bfloat16"
cfg_path.write_text(json.dumps(cfg, indent=2))

# Repack into Haru's layout.
haru_config = json.loads((snapshot / "config.json").read_text())
out_dir.mkdir(parents=True, exist_ok=True)
packed: dict[str, torch.Tensor] = {}
for shard in sorted(quant_dir.glob("*.safetensors")):
    with safe_open(str(shard), "pt") as f:
        for key in f.keys():
            if key.startswith("lm_head."):
                continue
            assert key.startswith("model."), key
            packed["lm." + key[len("model."):]] = f.get_tensor(key)
with safe_open(str(snapshot / "model.safetensors"), "pt") as f:
    for key in f.keys():
        if not key.startswith("lm."):
            packed[key] = f.get_tensor(key)
save_file(packed, str(out_dir / "model.safetensors"), metadata={"format": "pt"})
out_cfg = dict(haru_config)
out_cfg["quantization_config"] = cfg["quantization_config"]
(out_dir / "config.json").write_text(json.dumps(out_cfg, indent=2) + "\n")
for fname in ("tokenizer.json", "tokenizer_config.json"):
    (out_dir / fname).unlink(missing_ok=True)
    shutil.copy(snapshot / fname, out_dir / fname)
size = (out_dir / "model.safetensors").stat().st_size
log(f"repacked {out_dir.name}: {len(packed)} tensors, {size / 2**30:.2f} GiB")
