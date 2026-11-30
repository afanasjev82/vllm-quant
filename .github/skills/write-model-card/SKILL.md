---
name: write-model-card
description: Write or update the Hugging Face model card for a vllm-quant catalog entry (catalog/<slug>/<scheme>.md), the README that ships with a converted checkpoint. Use when a card is missing, a new scheme was added, a deployment command must be corrected, or the user asks to "write/fix the model card" or "the readme".
---

# Write a model card

A card is a Markdown template living next to its recipe:
`catalog/<slug>/<scheme>.md`. `vllm-quant convert` renders it with the recipe's
facts into `models/<Output-Name>/README.md`, which is what gets uploaded to the
Hub. Never hand-write the README in `models/` — it is git-ignored and is
overwritten on the next convert or `vllm-quant card --write`.

```
card template (prose + ${placeholders})   +   recipe facts   ->   README.md
```

## Placeholders

| Key | Value |
|---|---|
| `${model.id}` `${model.name}` `${model.family}` | Hub id, output name, family |
| `${model.architecture}` `${model.params}` `${model.active_params}` | architecture and sizes |
| `${model.size}` | params, with active params in parentheses for MoE |
| `${model.license}` | license, default `apache-2.0` |
| `${scheme.name}` `${scheme.title}` `${scheme.scheme_id}` | e.g. `nvfp4`, `NVFP4 (W4A4, ...)`, `NVFP4` |
| `${scheme.summary}` | one-sentence scheme description, safe to paste |
| `${quant.ignore}` `${quant.pipeline}` | ignored layers (backticked), calibration pipeline |
| `${calibration.dataset}` `${calibration.split}` `${calibration.source}` | Hub dataset, split, either as `dataset [split]` or the local path |
| `${calibration.num_samples}` `${calibration.max_seq_length}` | calibration settings |
| `${card.repo}` `${card.author}` `${card.tags}` | Hub repo id, author, YAML tag block (already indented) |
| `${output.name}` `${output.dir}` | output directory name / path |
| `${command}` | the `vllm-quant convert ...` command that reproduces the output |
| `${convert.args}` | the same command's arguments (`convert <slug> --scheme <scheme>`), for `./vq ${convert.args}` |
| `${recipe.slug}` `${project.url}` | catalog slug, and the GitHub URL of this repo |

Resolution rules: only `${lowercase.dotted}` is substituted. `${UPPER_CASE}`,
bare `$`, `${var}` placeholders inside prompts, and JSON braces pass through
untouched — so `${CUTE_DSL_ARCH}` and `--compilation-config='{"...": 1}'` are
fine. An unknown lowercase placeholder is an error.

## Structure

Copy the closest existing card as the starting point — they are already written
in the house style:

- `catalog/hy-mt3-7b/nvfp4.md` — dense model, Blackwell deployment
- `catalog/hy-mt3-30b-a3b/w4a16.md` — MoE, 24 GB GPU deployment

Required sections, in this order:

1. YAML front matter: `base_model`, `base_model_relation: quantized`, `license`,
   `pipeline_tag: translation`, `library_name: transformers`, `quantized_by:
   ${card.author}`, `tags:` + `${card.tags}` on its own line.
2. `# ${output.name}` and one paragraph: what the base model is, what the
   quantization is, which format, which GPUs it targets.
3. `## Quantization Details` — bullet list: base model with size and
   architecture, method (modifier, scheme, group size), ignored layers,
   calibration dataset and length, runtime requirement (`transformers>=5.6` for
   Hy models).
4. Deployment — one fenced `bash` block with a complete, runnable `vllm serve`
   for a specific GPU class, and the GPU class named in the heading. Real flags
   only: `--max-model-len`, `--gpu-memory-utilization`, `--kv-cache-dtype`,
   `--served-model-name=${model.family}-...`, `--trust-remote-code`.
5. `## Reproduce` — a link to ${project.url}, then `git clone` + `./vq ${convert.args}` (Docker), and the native `uv run vllm-quant ...` alternative. Copy it from an existing card.
6. `## License` — inherits from the base model.

## Rules

- **Placeholders, not hard-coded strings.** The model id, sizes, ignore list and
  calibration numbers must come from the recipe; only prose and the vLLM command
  are literal.
- **One deployment recipe per card.** If two GPU classes differ materially, say
  so in prose and show the conservative one.
- **State the hardware requirement.** NVFP4 cards say Blackwell
  (DGX Spark GB10 / RTX 5090 / B200) and export `CUTE_DSL_ARCH=sm_121a` where
  relevant. W4A16 cards say which 24 GB cards work.
- **No claims you cannot verify.** Do not add benchmark numbers, speedups or
  accuracy deltas unless the user supplied measurements.
- **Keep it honest about the trap.** MoE cards mention sequential onloading and
  `moe_calibrate_all_experts`; NVFP4 cards mention that activation scales are
  calibrated (not data-free).

## Verify

```bash
uv run vllm-quant card <slug> -s <scheme>          # prints the rendered card
uv run vllm-quant card <slug> -s <scheme> --write  # writes it next to the weights
```

Check, in the rendered text:

- no `${...}`, no `TODO`, no placeholder-looking leftovers;
- front matter parses as YAML (`tags:` block indented consistently);
- the fenced bash block is complete and ends with a closing ```` ``` ````;
- `served-model-name` matches the family, not a leftover from the copied card.

## Done means

- `catalog/<slug>/<scheme>.md` is committed with the recipe it belongs to.
- `vllm-quant card ... --write` regenerates the same content without errors.
