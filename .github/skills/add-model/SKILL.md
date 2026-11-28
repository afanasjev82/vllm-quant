---
name: add-model
description: Add a new base model to the hy-quant catalog (recipe.toml plus model card templates) so it can be quantized, published and reproduced. Use when the user names a new Hugging Face model to support, says "add this model", "support <model-id>", or wants another quantization scheme for an existing model.
---

# Add a model to the catalog

One model = one directory under `catalog/`. There is no central registry to edit.

```
catalog/<slug>/
    recipe.toml     model id, loader quirks, calibration, ignore list, Hub repos
    w4a16.md        card template for the w4a16 output
    nvfp4.md        card template for the nvfp4 output
```

`<slug>` is lowercase (`hy-mt3-1.8b`). The slug is the CLI name:
`hy-quant convert hy-mt3-1.8b`.

## Steps

1. **Get the facts before writing anything.** Fetch the model card and
   `config.json` from the Hub. You need, at minimum:
   - `model_type` / `architectures` (decides `load_context`, see traps)
   - total and active parameter counts (MoE models)
   - license (defaults to `apache-2.0`, but verify)

2. **Scaffold:**

   ```bash
   uv run hy-quant new <slug> \
     --model-id tencent/Hy-MT3-1.8B \
     --schemes w4a16 nvfp4 \
     --family hy-mt3 \
     --architecture "hunyuan_v1_dense (dense)" \
     --params 1.8B
   ```

   This writes `catalog/<slug>/recipe.toml` plus one card per scheme, pre-filled
   from the CLI arguments. `--name` overrides the output name derived from
   `--model-id`. `--force` overwrites an existing entry.

3. **Fix the trap fields in `recipe.toml`.**

   - `load_context = true` **if the model stores routed experts as fused 3-D
     parameters** (transformers `hy_v3`, i.e. Hy-MT2-30B-A3B / Hy-MT3-30B-A3B).
     Fused-expert recipes must also set:

     ```toml
     device_map = "none"
     low_cpu_mem_usage = true

     [quant]
     pipeline = "sequential"
     moe_calibrate_all_experts = true
     ignore = ["lm_head", 're:.*mlp\.gate$']
     ```

   - `device_map = "cuda"` for models that fit on one GPU without offloading.
   - Dense models need neither `load_context` nor `pipeline`.
   - Keep `ignore = ["lm_head"]`: for translation models the vocabulary is huge
     (120k-128k) and quantizing the head costs accuracy for little memory.

4. **Write each card** with the `write-model-card` skill. A stub card with TODOs
   is not finished work.

5. **Verify without converting:**

   ```bash
   uv run hy-quant convert <slug> --dry-run    # plan: modifier, ignore, calibration, output
   uv run hy-quant card <slug> -s w4a16        # rendered card, no unresolved placeholders
   uv run hy-quant list                        # entry appears, status "missing"
   ```

   `--dry-run` prints exactly what `oneshot` will receive. Read it: a wrong
   `pipeline` or a missing `moe_calibrate_all_experts` is visible there and
   nowhere else before a multi-hour run.

6. **Convert and publish:**

   ```bash
   uv run hy-quant convert <slug>              # every scheme the recipe declares
   uv run hy-quant upload <slug> --dry-run     # target repo, file count, size, token
   uv run hy-quant upload <slug>
   ```

## Traps

- **Group-size divisibility.** W4A16 uses group size 128. Any quantized `Linear`
  whose input width or output width is not a multiple of 128 fails at
  `oneshot` time (`columns % group_size == 0`). Check `intermediate_size`,
  `moe_intermediate_size`, `hidden_size` in `config.json`; add the offending
  layer regex to `[quant] ignore` if it cannot be avoided.
- **`transformers` version.** Hy-MT2/Hy-MT3 need `transformers>=5.6` for native
  `hy_v3` / `hunyuan_v1_dense`. A model with no native implementation needs
  `trust_remote_code = true` and may not be linearizable — check
  `has_linearize_load_mappings("<model_type>")` before promising MoE support.
- **`nvfp4` needs Blackwell** (compute capability >= 10.0). Only declare the
  scheme for models you can actually convert on this machine; `convert` refuses
  up front rather than failing mid-calibration.
- **Do not invent card placeholders.** The full set is in the `write-model-card`
  skill. Unknown lowercase `${...}` placeholders are a hard error.

## Calibration

Use the shared profile — do not leave the default:

```toml
[calibration]
profile = "opus-100-translation"
```

It mixes 12 `Helsinki-NLP/opus-100` pairs (24 directions) as short translation
prompts in the model's own instruction format: ~8192 rows, ~302k tokens, packed
into `max_seq_length` blocks via `concatenate_data`. **Size calibration by token
budget, not sample count**: opus-100 rows are ~37 tokens, so a naive
`num_samples = 256` would be an 8k-token calibration — 35x less signal than the
286k-token English-chat setup it replaced. Always measure before choosing:

```bash
python - <<'EOF'
from transformers import AutoTokenizer
from hy_quant.quantize import _load_calibration
from hy_quant.recipes import find_recipe
r = find_recipe("<slug>"); tok = AutoTokenizer.from_pretrained(r.model.id)
ds = _load_calibration(r, tok)
lens = [len(tok(t, add_special_tokens=False)["input_ids"]) for t in ds["text"]]
print(len(ds), sum(lens), sorted(lens)[len(lens)//2])
EOF
```

Target >= 250k tokens. Only override `num_samples` / `max_seq_length` / `split`
when a profile is in use. For languages the profile misses (en-km, en-my, en-si,
en-ne, en-ml, en-ka, en-hy, en-zu ...), declare `[[pairs]]` inline with the
inference `prompt`; both are documented in the README's calibration section.

## Done means

- `convert --dry-run` plan matches the model (especially `load_context`/`pipeline`).
- Cards render with no leftovers and no TODOs, and the vLLM command is real.
- `hy-quant list` shows the entry.
- Committed as `feat(catalog): add <slug>` together with its cards.
