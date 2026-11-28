# hy-quant

A thin, recipe-driven wrapper around [llm-compressor](https://github.com/vllm-project/llm-compressor)
for producing `compressed-tensors` checkpoints of the Tencent Hunyuan **Hy-MT**
translation models, ready for vLLM.

Two axes decide the output:

| Axis | Where it lives | Examples |
|---|---|---|
| **what** — the base model | `recipes/<slug>.toml` | `hy-mt2-7b`, `hy-mt3-30b-a3b` |
| **how** — the quantization scheme | `src/hy_quant/schemes.py` | `w4a16`, `nvfp4` |

Adding a model is a TOML file plus a Markdown model card. Adding a scheme is one
`Scheme(...)` entry. No new Python script per model.

## Install

The repo ships a `.venv` with the full CUDA toolchain, so the fast path is an
editable install that leaves `torch` untouched:

```bash
uv pip install --python .venv/bin/python --no-deps -e .
.venv/bin/hy-quant --help
```

On a fresh machine, install the CUDA build of PyTorch **first** (the correct wheel
index depends on the device — see `presets/` in the sibling repos), then:

```bash
uv sync --inexact
```

`--inexact` keeps the GPU-specific torch package that `uv` would otherwise replace
with the plain PyPI build.

## Use

```bash
hy-quant list                              # recipe x scheme matrix + what is already converted
hy-quant schemes                           # schemes, aliases and GPU requirements
hy-quant convert hy-mt3-7b                 # every scheme the recipe declares
hy-quant convert hy-mt3-30b-a3b -s nvfp4   # one scheme
hy-quant convert --all --dry-run           # show the plan, load nothing
hy-quant convert --all                     # convert everything missing (existing outputs are skipped)
hy-quant convert hy-mt3-30b-a3b --force    # re-quantize
hy-quant card hy-mt3-30b-a3b -s nvfp4      # render the model card to stdout
hy-quant card --all --write                # refresh every README.md in models/ without converting
```

Useful overrides: `--num-samples`, `--max-seq-length`, `--device-map`,
`--no-card`, `--models-dir` / `--recipes-dir` / `--cards-dir`.

Converted checkpoints land in `models/` (git-ignored). Each output directory gets
the weights, the tokenizer, llm-compressor's `recipe.yaml`, and a rendered
`README.md` model card.

## Layout

```
recipes/                     one TOML per base model (committed)
cards/                       one Markdown template per output (committed)
src/hy_quant/
  cli.py                     argparse front end: list | schemes | convert | card
  quantize.py                the pipeline: load -> calibrate -> oneshot -> save -> card
  schemes.py                 scheme registry (modifier, suffix, hardware needs)
  recipes.py                 recipe schema, validation, discovery
  cards.py                   template rendering
models/                      converted checkpoints (git-ignored)
```

`convert --dry-run` prints the exact modifier, ignore list, calibration set,
`oneshot` flags and destination for each planned output — the fastest way to
review a recipe change without a GPU.

## Adding a model

1. Drop `recipes/<slug>.toml`:

   ```toml
   schemes = ["w4a16", "nvfp4"]        # which schemes to support

   [model]
   id = "tencent/Hy-MT4-7B"
   name = "Hy-MT4-7B"                  # used for the output directory name
   family = "hy-mt4"                   # used in served-model-name etc.
   architecture = "hunyuan_v1_dense (dense)"
   params = "7B"
   load_context = false                # true for fused-expert MoE models (see below)
   device_map = "cuda"

   [calibration]
   dataset = "HuggingFaceH4/ultrachat_200k"
   split = "train_sft"
   num_samples = 256
   max_seq_length = 2048

   [quant]
   ignore = ["lm_head"]

   [cards.w4a16]
   repo = "afanasjev/Hy-MT4-7B-W4A16-Marlin"
   tags = ["hy-mt4", "w4a16", "gptq", "marlin", "vllm", "translation"]
   ```

2. Drop `cards/<slug>-<scheme>.md` — the model card, with `${...}` placeholders
   from the table below.
3. `hy-quant convert <slug> --dry-run`, then `hy-quant convert <slug>`.

### `load_context` — the one trap

Some MoE implementations (transformers' `hy_v3`, i.e. Hy-MT2-30B-A3B and
Hy-MT3-30B-A3B) store the routed experts as **fused 3-D parameters**, not
`nn.Linear`. A `targets = "Linear"` recipe cannot see those, so the conversion
"finishes" while every expert stays in bfloat16.

`load_context = true` loads the model inside
`llmcompressor.utils.load_context()`, which linearizes the experts into
`mlp.experts.<i>.{gate,up,down}_proj` Linear modules that the recipe can quantify.
The pipeline additionally verifies after loading that no fused MoE module is left
(`_assert_experts_linearized`) and refuses to continue otherwise.

Fused-expert recipes also use `pipeline = "sequential"` (layer-by-layer
onloading, so a 30B model fits on one GPU) and `moe_calibrate_all_experts = true`
(so every expert sees calibration data instead of only the popular ones).

### Schemes

| Scheme | Modifier | Output suffix | Hardware |
|---|---|---|---|
| `w4a16` | `GPTQModifier(scheme="W4A16")` | `-W4A16-Marlin` | any NVIDIA GPU |
| `nvfp4` | `QuantizationModifier(scheme="NVFP4")` | `-NVFP4` | Blackwell (compute capability ≥ 10.0) |

`nvfp4` is refused up front on unsupported hardware instead of failing halfway
through calibration. Aliases are accepted on the command line (`marlin`,
`merlin`, `gptq`, `fp4`, `w4a4`, ...).

### Card placeholders

Templates are plain Markdown; `${lowercase.dotted.key}` is substituted:

| Key | Meaning |
|---|---|
| `${model.id}` `${model.name}` `${model.family}` | from `[model]` |
| `${model.architecture}` `${model.params}` `${model.active_params}` `${model.size}` | ditto (`size` fuses params + active params) |
| `${model.license}` | default `apache-2.0` |
| `${scheme.name}` `${scheme.title}` `${scheme.summary}` `${scheme.scheme_id}` | from the scheme |
| `${quant.ignore}` `${quant.pipeline}` | from `[quant]` |
| `${calibration.dataset}` `${calibration.split}` `${calibration.num_samples}` `${calibration.max_seq_length}` | from `[calibration]` |
| `${card.repo}` `${card.author}` `${card.tags}` | from `[cards.<scheme>]` |
| `${output.name}` `${output.dir}` | destination directory |
| `${command}` | the `hy-quant convert ...` command that reproduces the output |

Anything else is copied through untouched: `${UPPER_CASE}` shell variables,
`$` signs and JSON braces in deployment snippets are safe. An unknown *lowercase*
placeholder is an error, which catches template typos.

## Publishing

`convert` prints the `hf upload` command for the card's `repo`; the rendered
`models/<output>/README.md` is the model card that ships with the weights.

```bash
hf upload afanasjev/Hy-MT3-30B-A3B-NVFP4 models/Hy-MT3-30B-A3B-NVFP4 . --repo-type model
```

## License

Apache-2.0. The quantized checkpoints inherit the license of their base models.
