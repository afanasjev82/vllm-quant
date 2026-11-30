"""Copy every non-quantized tensor of the base model back into a quantized checkpoint (undo the
offset-norm bf16 round trip of llm-compressor; quantization itself never changes these tensors)."""
import sys
from pathlib import Path
from safetensors import safe_open
from safetensors.torch import save_file
snap, target, prefix = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]   # prefix: "lm." or "model."
shards = sorted(target.glob("*.safetensors"))
with safe_open(str(snap / "model.safetensors"), "pt") as base:
    base_keys = set(base.keys())
    for shard in shards:
        with safe_open(str(shard), "pt") as f:
            meta = f.metadata()
            tensors = {k: f.get_tensor(k) for k in f.keys()}
        restored = 0
        for k in list(tensors):
            src = "lm." + k[len(prefix):] if k.startswith(prefix) else k
            if src in base_keys and not k.endswith(("weight_packed", "weight_scale", "weight_shape", "weight_zero_point")):
                b = base.get_tensor(src)
                if b.shape == tensors[k].shape and b.dtype == tensors[k].dtype:
                    if not (b == tensors[k]).all():
                        restored += 1
                    tensors[k] = b
        save_file(tensors, str(shard), metadata=meta or {"format": "pt"})
        print(f"{shard.parent.name}/{shard.name}: restored {restored} tensors")
