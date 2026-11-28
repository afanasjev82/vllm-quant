# hy-quant

A thin, recipe-driven wrapper around [llm-compressor](https://github.com/vllm-project/llm-compressor)
that produces `compressed-tensors` checkpoints for vLLM and publishes them to the
Hugging Face Hub.

Two axes decide the output:

| Axis | Where it lives | Examples |
|---|---|---|
| **what** — the base model | `catalog/<slug>/recipe.toml` | `hy-mt2-7b`, `hy-mt3-30b-a3b` |
| **how** — the quantization scheme | `src/hy_quant/schemes.py` | `w4a16`, `nvfp4` |

Adding a model is one catalog directory (a TOML plus one Markdown card per
scheme). Adding a scheme is one `Scheme(...)` entry. There is no per-model Python.

Nothing in the pipeline knows about Hunyuan or translation: model-specific
behaviour lives in the recipe (`load_context`, `pipeline`, `ignore`, calibration),
so any causal LM that `transformers` can load is a candidate.

## Install

```bash
uv sync --inexact
uv run hy-quant --help
```

`pyproject.toml` points `torch` at PyTorch's own wheel index instead of PyPI
(which serves the CPU build):

```toml
[[tool.uv.index]]
name = "pytorch-cu132"
url = "https://download.pytorch.org/whl/cu132"
explicit = true

[tool.uv.sources]
torch = [{ index = "pytorch-cu132", marker = "sys_platform == 'linux'" }]
```

`cu132` targets Blackwell — DGX Spark (GB10, sm_121a), RTX 50xx, B200 — and is the
only generation publishing aarch64 SBSA wheels alongside cu130. For Ada/Hopper
(RTX 3090/4090, A100, H100) switch the URL to `cu126`.

If the venv already has a working GPU build, install just the package without
letting `uv` touch `torch`:

```bash
uv pip install --python .venv/bin/python --no-deps -e .
```

## Secrets

`HF_TOKEN` and the optional overrides come from the environment or a local
`.env` (git-ignored):

```bash
cp .env.example .env
chmod 600 .env
$EDITOR .env      # HF_TOKEN=hf_...
```

Real environment variables always win over `.env`, so `HF_TOKEN=hf_... uv run
hy-quant upload` overrides the file and CI needs no `.env`. `--env-file <path>`
loads a different file; `--env-file /dev/null` ignores `.env`.

| Key | Used by |
|---|---|
| `HF_TOKEN` | `hy-quant upload` (falls back to `HUGGING_FACE_HUB_TOKEN`, then `hf login`) |
| `HF_NAMESPACE` | default upload namespace, instead of editing every recipe |
| `HF_HOME` | Hugging Face cache for base-model downloads |
| `HY_QUANT_CATALOG` `HY_QUANT_MODELS` | redirect the catalog / output directories |

## Use

```bash
hy-quant list                              # catalog matrix: converted or missing, with sizes
hy-quant schemes                           # schemes, aliases, GPU requirements
hy-quant new my-model --model-id tencent/My-Model --schemes w4a16 nvfp4   # scaffold an entry
hy-quant convert hy-mt3-7b                 # every scheme the recipe declares
hy-quant convert hy-mt3-30b-a3b -s nvfp4   # one scheme
hy-quant convert --all --dry-run           # print the plan, load nothing
hy-quant convert --all                     # convert everything still missing
hy-quant convert hy-mt3-30b-a3b --force    # re-quantize
hy-quant card hy-mt3-30b-a3b -s nvfp4      # render a card to stdout
hy-quant card --all --write                # refresh README.md files without converting
hy-quant upload hy-mt3-30b-a3b -s nvfp4    # publish (add --dry-run first)
```

Overrides: `--num-samples`, `--max-seq-length`, `--device-map`, `--no-card`,
`--catalog-dir`, `--models-dir`.

### Does it re-run or skip?

| Command | Existing output | Behaviour |
|---|---|---|
| `convert` | weights present | **skips** the quantization (the expensive part), rewrites `README.md` from the card template |
| `convert --force` | weights present | re-quantizes, overwriting the output |
| `upload` | repo already matches | **skips** — remote file list and sizes are compared first |
| `upload --force` | repo already matches | uploads and commits again |
| `upload --dry-run` | — | prints repo, file count, size, token and the equivalent `hf upload` command |

`convert` considers an output finished when `model.safetensors` (or its index)
exists — that keeps a `--dry-run` or an interrupted load from being mistaken for
a completed conversion. Nothing is deleted implicitly; use `--force` to redo.

## Layout

```
catalog/                     committed
  hy-mt3-30b-a3b/
    recipe.toml              model, calibration, quant settings, Hub repos
    w4a16.md                 card template for the w4a16 output
    nvfp4.md                 card template for the nvfp4 output
src/hy_quant/
  cli.py                     list | schemes | new | convert | upload | card
  quantize.py                load -> calibrate -> oneshot -> save -> card
  publish.py                 Hub upload with change detection
  report.py                  aligned/coloured terminal report (no rich dependency)
  schemes.py                 scheme registry (modifier, suffix, hardware needs)
  recipes.py                 catalog parsing and validation
  cards.py                   template rendering
  env.py                     dependency-free .env loader
models/                      converted checkpoints (git-ignored)
.env                         HF_TOKEN and friends (git-ignored)
.github/skills/              agent skills: add-model, write-model-card
```

`convert --dry-run` prints the exact modifier, ignore list, calibration set,
`oneshot` flags and destination for each planned output — the fastest way to
review a recipe change without a GPU.

## Adding a model

One directory per model. `hy-quant new` scaffolds it; the `add-model` skill in
`.github/skills/add-model` has the full checklist, and `write-model-card` covers
the prose.

```bash
uv run hy-quant new hy-mt4-7b --model-id tencent/Hy-MT4-7B --schemes w4a16 nvfp4 \
    --family hy-mt4 --architecture "hunyuan_v1_dense (dense)" --params 7B
uv run hy-quant convert hy-mt4-7b --dry-run
```

```toml
# catalog/hy-mt4-7b/recipe.toml
schemes = ["w4a16", "nvfp4"]

[model]
id = "tencent/Hy-MT4-7B"
name = "Hy-MT4-7B"                  # output directory = <name><scheme suffix>
family = "hy-mt4"                   # used in served-model-name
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

### `load_context` — the one trap

Some MoE implementations (transformers' `hy_v3`, i.e. Hy-MT2-30B-A3B and
Hy-MT3-30B-A3B) store routed experts as **fused 3-D parameters**, not
`nn.Linear`. A `targets = "Linear"` recipe cannot see those, so a conversion can
"finish" while every expert stays in bfloat16.

`load_context = true` loads the model inside `llmcompressor.utils.load_context()`,
which linearizes the experts into `mlp.experts.<i>.{gate,up,down}_proj` Linear
modules that the recipe can quantize. After loading, the pipeline verifies that no
fused MoE module is left and refuses to continue otherwise.

Fused-expert recipes also use `pipeline = "sequential"` (layer-by-layer
onloading, so a 30B model fits on one GPU) and `moe_calibrate_all_experts = true`
(so every expert sees calibration data, not only the popular ones).

## Schemes

| Scheme | Modifier | Output suffix | Hardware |
|---|---|---|---|
| `w4a16` | `GPTQModifier(scheme="W4A16")` | `-W4A16-Marlin` | any NVIDIA GPU |
| `nvfp4` | `QuantizationModifier(scheme="NVFP4")` | `-NVFP4` | Blackwell (compute capability ≥ 10.0) |

Aliases work on the command line (`marlin`, `merlin`, `gptq`, `int4`, `fp4`,
`w4a4`). `nvfp4` is refused up front on unsupported hardware rather than failing
halfway through calibration.

## Choosing settings for the hardware

- **DGX Spark / GB10 (sm_121a, 128 GB unified, ~273 GB/s).** Decoding is
  memory-bandwidth bound, so weight traffic dominates: `nvfp4` (4-bit weights *and*
  activations) is the best fit for the 7B and for the 30B-A3B MoE. Serve with
  `--kv-cache-dtype=fp8` and `CUTE_DSL_ARCH=sm_121a`.
- **RTX 3090 / 4090 (24 GB).** No FP4 tensor cores, so `w4a16` with Marlin
  kernels is the right target; `nvfp4` would not accelerate anything.
- **Both `w4a16` schemes require group-size divisibility.** Group size is 128, so
  every quantized `Linear` needs inputs and outputs that are multiples of 128.
  Hy models are fine (`hidden_size` 2048/4096, `moe_intermediate_size` 768); a
  model that is not will fail with a `columns % group_size == 0` error.
- **Keep `lm_head` in high precision.** For these translation models the
  vocabulary is 120k–128k tokens, so the head is a large, accuracy-sensitive
  tensor. Same for MoE router gates (`re:.*mlp\.gate$`): quantizing them changes
  routing.

Tunables, all in `[quant]` / `[quant.gptq]`:

```toml
[quant]
ignore = ["lm_head"]
pipeline = "sequential"            # required for models bigger than VRAM
moe_calibrate_all_experts = true   # MoE only
min_tokens_per_module = 0.005      # MoE only: warn on starved experts

[quant.gptq]                       # w4a16 only; defaults match llm-compressor
block_size = 128
dampening_frac = 0.01
actorder = "static"                # try "group" for better accuracy, slower quantize
```

**Calibration matters more than any knob.** These models translate between 100+
Languages, so calibrating on English chat leaves the activation statistics of every
non-English script and language pair unrepresented — which is exactly what NVFP4's
static activation scales and GPTQ's per-layer Hessian need to see.

The catalog therefore uses a shared **calibration profile**,
`calibration/profiles/opus-100-translation.toml`:

```toml
[calibration]
profile = "opus-100-translation"
```

The profile mixes 12 `Helsinki-NLP/opus-100` language pairs (24 directions) in the
model's own instruction format, covering Germanic/Romance/Slavic/Turkic, CJK,
Arabic and Hebrew (RTL), Devanagari, Thai (no word spacing) and Vietnamese
(diacritics). Sizing is by **token budget**, not sample count: these are single
sentences (~37 tokens), so 8192 rows ≈ 302k tokens — the same budget the old
256 × ~1116-token English-chat setup had. `concatenate_data = true` packs those
short rows into `max_seq_length` blocks, so calibration runs ~150 forward passes
instead of 8192.

A profile owns the data; a recipe may only override `num_samples`,
`max_seq_length` and `split`:

```toml
[calibration]
profile = "opus-100-translation"
num_samples = 4096          # cheaper, still ~150k tokens
```

For anything the profile does not cover, declare pairs inline (any dataset with a
`{"translation": {src: ..., tgt: ...}}` column and `src-tgt` configs):

```toml
[calibration]
dataset = "Helsinki-NLP/opus-100"
split = "train"
num_samples = 4096
max_seq_length = 2048
concatenate_data = true
prompt = """Translate the following text into {target_lang}. Note that you should only output the translated result without any additional explanation:

{source_text}"""

[[pairs]]
config = "en-km"              # bidirectional by default

[[pairs]]
config = "en-my"
bidirectional = false
```

A plain local file works too — `path` instead of `dataset` (`text_column`, or a
`messages` column that is chat-template formatted automatically). `path`,
`dataset` and `profile` are mutually exclusive.

## Model cards

Cards are templates next to the recipe (`catalog/<slug>/<scheme>.md`) rendered
with `${lowercase.dotted}` placeholders:

| Key | Meaning |
|---|---|
| `${model.id}` `${model.name}` `${model.family}` | from `[model]` |
| `${model.architecture}` `${model.params}` `${model.active_params}` `${model.size}` | ditto (`size` fuses total + active) |
| `${model.license}` | default `apache-2.0` |
| `${scheme.name}` `${scheme.title}` `${scheme.summary}` `${scheme.scheme_id}` | from the scheme |
| `${quant.ignore}` `${quant.pipeline}` | from `[quant]` |
| `${calibration.dataset}` `${calibration.split}` `${calibration.source}` `${calibration.num_samples}` `${calibration.max_seq_length}` | from `[calibration]` |
| `${card.repo}` `${card.author}` `${card.tags}` | from `[cards.<scheme>]` |
| `${output.name}` `${output.dir}` | destination |
| `${command}` | the `hy-quant convert ...` command that reproduces the output |

Everything else is copied through: `${UPPER_CASE}` shell variables, `$` and JSON
braces in deployment snippets are safe. An unknown *lowercase* placeholder is an
error, which catches typos. `hy-quant card --write` skips models that were never
converted instead of creating empty output directories.

## Publishing

`hy-quant upload` creates the repository if needed and pushes the output folder.
The target comes from `[cards.<scheme>] repo`:

```bash
hy-quant upload hy-mt3-30b-a3b -s nvfp4              # -> afanasjev/Hy-MT3-30B-A3B-NVFP4
hy-quant upload --all --namespace myfork             # retarget every converted output
hy-quant upload hy-mt3-7b -s nvfp4 --private         # create the repo as private
hy-quant upload hy-mt3-7b -s nvfp4 --revision exp1   # push to a branch
hy-quant upload hy-mt3-7b -s nvfp4 --create-pr       # open a PR instead of pushing
```

It uses `huggingface_hub` directly (no `hf` CLI), renders a missing `README.md`
first, ignores `models/` scratch files (`offload_folder/`, `*.tmp`, `.git*`), and
reports the commit URL. Uploads that would change nothing are skipped. The
equivalent CLI command is printed by `--dry-run`:

```bash
hf upload afanasjev/Hy-MT3-30B-A3B-NVFP4 models/Hy-MT3-30B-A3B-NVFP4 --repo-type model
```

## License

Apache-2.0. Quantized checkpoints inherit the license of their base models.
