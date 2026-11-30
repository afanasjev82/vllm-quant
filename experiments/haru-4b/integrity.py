"""Check a repacked Haru checkpoint against the base model, one tensor at a time."""
import json, re, sys
import torch
from safetensors import safe_open
snap, ckpt = sys.argv[1], sys.argv[2]
FUSED = [("linear_attn.in_proj_qkv", "linear_attn.in_proj_z"), ("linear_attn.in_proj_b", "linear_attn.in_proj_a"),
         ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"), ("mlp.gate_proj", "mlp.up_proj")]
problems = []
with safe_open(f"{snap}/model.safetensors", "pt") as base, safe_open(f"{ckpt}/model.safetensors", "pt") as new:
    bk, nk = set(base.keys()), set(new.keys())
    quantized = {k[: -len(".weight_packed")] for k in nk if k.endswith(".weight_packed")}
    expected = set()
    for k in bk:
        mod = k[: -len(".weight")] if k.endswith(".weight") else None
        if mod in quantized:
            expected |= {f"{mod}.weight_packed", f"{mod}.weight_scale", f"{mod}.weight_shape"}
        else:
            expected.add(k)
    if nk != expected:
        problems.append(f"key set differs: missing {sorted(expected - nk)[:5]}, extra {sorted(nk - expected)[:5]}")
    same = 0
    for k in sorted(bk & nk):
        a, b = base.get_tensor(k), new.get_tensor(k)
        if a.dtype != b.dtype or a.shape != b.shape or not torch.equal(a, b):
            problems.append(f"changed: {k} {a.dtype}{tuple(a.shape)} -> {b.dtype}{tuple(b.shape)}")
        else:
            same += 1
    for mod in sorted(quantized):
        shape = new.get_tensor(f"{mod}.weight_shape").tolist()
        if shape != list(base.get_slice(f"{mod}.weight").get_shape()):
            problems.append(f"weight_shape mismatch {mod}: {shape}")
    # fused groups must be all-or-nothing
    layers = {re.match(r"lm\.layers\.(\d+)\.", m).group(1) for m in quantized}
    for i in range(32):
        for group in FUSED:
            mods = [f"lm.layers.{i}.{g}" for g in group]
            present = [m for m in mods if f"{m}.weight" in bk]
            if not present:
                continue
            q = [m in quantized for m in present]
            if any(q) and not all(q):
                problems.append(f"fused group partly quantized: {present} {q}")
base_cfg = json.load(open(f"{snap}/config.json")); new_cfg = json.load(open(f"{ckpt}/config.json"))
qc = new_cfg.pop("quantization_config", None)
if new_cfg != base_cfg:
    problems.append("config.json differs from the base beyond quantization_config")
non_lm_new = [k for k in nk if not k.startswith("lm.")]
print(f"{ckpt.rsplit('/', 1)[-1]}: {len(quantized)} quantized Linear layers, {same} tensors byte-identical to base "
      f"({len(non_lm_new)} non-lm), quantization_config {'present' if qc else 'MISSING'}")
print("OK" if not problems else "PROBLEMS:\n  " + "\n  ".join(problems[:20]))
