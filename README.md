# vllm-quant

A thin, recipe-driven wrapper around [llm-compressor](https://github.com/vllm-project/llm-compressor)
that produces `compressed-tensors` checkpoints for vLLM and publishes them to the
Hugging Face Hub.

Two axes decide the output:

| Axis | Where it lives | Examples |
|---|---|---|
| **what** — the base model | `catalog/<slug>/recipe.toml` | `hy-mt2-7b`, `hy-mt3-30b-a3b` |
| **how** — the quantization scheme | `src/vllm_quant/schemes.py` | `w4a16`, `nvfp4` |

Adding a model is one catalog directory (a TOML plus one Markdown card per
scheme). Adding a scheme is one `Scheme(...)` entry. There is no per-model Python.

Nothing in the pipeline knows about Hunyuan or translation: model-specific
behaviour lives in the recipe (`load_context`, `pipeline`, `ignore`, calibration),
so any causal LM that `transformers` can load is a candidate.

Published so far (all on [huggingface.co/afanasjev](https://huggingface.co/afanasjev)):

| Base model | Checkpoints | Made with |
|---|---|---|
| tencent/Hy-MT3-7B | `Hy-MT3-7B-W4A16-Marlin`, `Hy-MT3-7B-NVFP4` | catalog `hy-mt3-7b` |
| tencent/Hy-MT2-7B | `Hy-MT2-7B-W4A16-Marlin` | catalog `hy-mt2-7b` |
| tencent/Hy-MT3-30B-A3B | `Hy-MT3-30B-A3B-W4A16-Marlin`, `Hy-MT3-30B-A3B-NVFP4` | catalog `hy-mt3-30b-a3b` |
| tencent/Hy-MT2-30B-A3B | `Hy-MT2-30B-A3B-W4A16-Marlin` | catalog `hy-mt2-30b-a3b` |
| higurashi-ai/Haru-4B (speech-to-speech) | `Haru-4B-W4A16-Marlin`, `Haru-4B-W8A16-Marlin` | [`experiments/haru-4b/`](experiments/haru-4b/README.md) |

Models that do not fit the catalog path (no `transformers` class, calibration from
something other than chat text) are done as one-off runs under `experiments/`, with
their scripts and results kept next to a README.

## Running in Docker

The host needs only Docker (with Compose) and the NVIDIA container toolkit: no
Python, no `uv`, no CUDA wheels. Every command runs in the `vllm-quant:latest` image
(Python 3.12, the locked dependencies from `uv.lock`, torch cu132), with the
repository's data directories bind-mounted.

```bash
./build.sh                                   # optional: the first ./vq or ./start.sh builds it too
./vq list                                    # any vllm-quant command, foreground, throwaway container
./vq convert hy-mt3-7b -s w4a16 --dry-run
./start.sh convert hy-mt3-7b -s w4a16        # a long job, detached, logged to ./logs/
./logs.sh -f                                 # follow the newest job log (Ctrl+C stops following only)
./status.sh                                  # jobs, exit codes, last log lines, MemAvailable
./stop.sh                                    # stop the running job (SIGINT, 120 s grace); NAME, --all
./stop.sh --prune                            # only remove exited job containers (logs stay)
```

The first build downloads about 5-6 GB of wheels (15-30 minutes); later builds
reuse a BuildKit cache, and the image is rebuilt automatically when `src/`,
`pyproject.toml`, `uv.lock` or the Dockerfile change. `./vq --exec <cmd>` runs
anything in the container (`./vq --exec python -m unittest discover -s tests`),
`./vq --shell` opens a shell. `--cpu` (or `VQ_CPU=1`) before the command leaves
the GPU out, which is enough for `list`, `schemes`, `calibration`, `card`, the
tests and `--dry-run`.

| Host | Container | What |
|---|---|---|
| `./models` (`VQ_MODELS_DIR`, else `VLLM_QUANT_MODELS`) | `/app/models` | converted checkpoints (owned by your uid) |
| `./catalog` (`VQ_CATALOG_DIR`, else `VLLM_QUANT_CATALOG`) | `/app/catalog` | recipes and card templates (`vllm-quant new` writes here) |
| `./calibration` | `/app/calibration` (read-only) | calibration profiles and data |
| `~/.cache/huggingface` (`VQ_HF_HOME`, else `HF_HOME`) | `/hf` (`HF_HOME`) | base-model and dataset downloads, shared with native runs |
| `./.cache` | `/cache` | Triton / inductor / XDG caches |
| `./logs` | — | `./start.sh` job logs, `logs/<container>.log` |

Containers run as your uid/gid (`VQ_UID`/`VQ_GID`, default `id -u`/`id -g`), so
nothing in `models/` or `.cache/` ends up owned by root. `HF_HUB_OFFLINE`,
`HF_DATASETS_OFFLINE` and `NO_COLOR` are passed through from your shell when set.

**`.env` in Docker.** `.env` is not in the image and not mounted; the wrappers
read it on the host (or the file given with `--env-file`), with the same rules
as `vllm-quant` (your environment wins, quotes and surrounding spaces are
stripped). Only these keys are used: `HF_TOKEN`, `HUGGING_FACE_HUB_TOKEN` and
`HF_NAMESPACE` for `upload`/`publish`, and `HF_HOME`, `VLLM_QUANT_MODELS`,
`VLLM_QUANT_CATALOG` to choose the host directories in the table above (the
`VQ_*` variables override them). Anything else in `.env` is ignored, and
inside the container `VLLM_QUANT_*` always point at `/app/...`.

**Token.** For `upload`/`publish`, and only then, `./vq` and `./start.sh`
resolve the token as `vllm-quant` does (`HF_TOKEN`, then `HUGGING_FACE_HUB_TOKEN`;
environment first, then `.env`) and hand it to the container as a read-only
file (`HF_TOKEN_PATH=/run/secrets/hf_token`) from a private temporary directory
(`$XDG_RUNTIME_DIR`), never through the container's environment or a command
line. The file is deleted when the job ends, so a kept `./start.sh` upload
container holds no secret (`docker inspect` shows only the mount path). With no
token anywhere, `upload` falls back to an `hf login` token in the HF cache. The
wrappers warn when `.env` is readable by group or others (`chmod 600 .env`).
Other jobs cannot pick up an `hf login` token from the mounted cache
(`HF_TOKEN_PATH` points elsewhere).

**Memory preflight.** GPU memory is unified with system memory on DGX Spark and
is not charged to the container's cgroup, so a container memory limit protects
nothing; the wrappers check the host instead. Before a `convert` (not
`--dry-run`) they refuse when another vllm-quant container or a native
`.venv/bin/vllm-quant` is running, or when `MemAvailable` is below 40 GiB.
Only a convert of catalog slugs whose recipes do not mention `30b` counts as
small; anything else (a 30B slug, `--all` or an abbreviation such as `--al`, a
recipe path, a `--catalog-dir` override) needs 100 GiB (`VQ_MIN_GIB` changes
either number) and is refused while a vLLM/ltengine container runs. Global
options before the command (`./vq --models-dir ... convert ...`) are understood. `--force` before the vllm-quant command skips the memory and vLLM checks
(`convert ... --force` after the command is still vllm-quant's "re-quantize").
Inside the container a watchdog sends SIGINT, then SIGTERM after 60 s, when
`MemAvailable` drops below 6 GiB, and logs a `WATCHDOG` line.

A 30B conversion with the smartech-translate stack stopped:

```bash
(cd ../smartech-translate && ./stop.sh)        # frees ~40 GiB of unified memory
./start.sh convert hy-mt3-30b-a3b -s nvfp4
./logs.sh -f                                   # ~1-2 h; peaks near 93 GiB
(cd ../smartech-translate && ./start.sh -d)    # after ./status.sh shows exit code 0 (your usual start options)
```

The native setup below remains the alternative when a local venv is wanted.

## Install (native, without Docker)

```bash
uv sync --inexact
uv run vllm-quant --help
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
vllm-quant upload` overrides the file and CI needs no `.env`. `--env-file <path>`
loads a different file; `--env-file /dev/null` ignores `.env`.

| Key | Used by |
|---|---|
| `HF_TOKEN` | `vllm-quant upload` (falls back to `HUGGING_FACE_HUB_TOKEN`, then `hf login`) |
| `HF_NAMESPACE` | default upload namespace, instead of editing every recipe |
| `HF_HOME` | Hugging Face cache for base-model downloads |
| `VLLM_QUANT_CATALOG` `VLLM_QUANT_MODELS` | redirect the catalog / output directories |

## Use

```bash
vllm-quant list                              # catalog matrix: converted, stale or missing, with sizes
vllm-quant schemes                           # schemes, aliases, GPU requirements
vllm-quant new my-model --model-id tencent/My-Model --schemes w4a16 nvfp4   # scaffold an entry
vllm-quant convert hy-mt3-7b                 # every scheme the recipe declares
vllm-quant convert hy-mt3-30b-a3b -s nvfp4   # one scheme
vllm-quant convert --all --dry-run           # print the plan, load nothing
vllm-quant convert --all                     # convert everything still missing
vllm-quant convert hy-mt3-30b-a3b --force    # re-quantize
vllm-quant card hy-mt3-30b-a3b -s nvfp4      # render a card to stdout
vllm-quant card --all --write                # refresh README.md files without converting
vllm-quant calibration hy-mt3-7b             # describe the calibration set (tokenizer only, no GPU)
vllm-quant upload hy-mt3-30b-a3b -s nvfp4    # publish (add --dry-run first)
```

Overrides: `--num-samples`, `--max-seq-length`, `--device-map`, `--no-card`,
`--catalog-dir`, `--models-dir`.

### Does it re-run or skip?

| Command | Existing output | Behaviour |
|---|---|---|
| `convert` | weights present | **skips** the quantization (the expensive part), rewrites `README.md` from the card template |
| `convert` | weights present but `stale` | **skips** and leaves the card alone: the weights were calibrated with a different recipe |
| `convert --force` | weights present | re-quantizes, overwriting the output |
| `upload` | repo already matches | **skips** — the remote file list and content hashes are compared first |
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
src/vllm_quant/
  cli.py                     list | schemes | new | convert | upload | card | calibration
  quantize.py                calibration set -> load -> oneshot -> save -> card
  calibration.py             profiles, [calibration] schema, row sampling/rendering/packing
  publish.py                 Hub upload with change detection
  report.py                  aligned/coloured terminal report (no rich dependency)
  schemes.py                 scheme registry (modifier, suffix, hardware needs)
  recipes.py                 catalog parsing and validation
  cards.py                   template rendering
  env.py                     dependency-free .env loader
calibration/profiles/        shared calibration profiles (dataset, pairs, prompt, sample count)
tests/                       GPU-free, network-free unit tests
models/                      converted checkpoints (git-ignored)
.env                         HF_TOKEN and friends (git-ignored)
.github/skills/              agent skills: add-model, write-model-card
```

`convert --dry-run` prints the exact modifier, ignore list, calibration set,
`oneshot` flags and destination for each planned output — the fastest way to
review a recipe change without a GPU.

The unit tests need neither a GPU nor the network and run in a few seconds:

```bash
uv run python -m unittest discover -s tests
```

## Adding a model

One directory per model. `vllm-quant new` scaffolds it; the `add-model` skill in
`.github/skills/add-model` has the full checklist, and `write-model-card` covers
the prose.

```bash
uv run vllm-quant new hy-mt4-7b --model-id tencent/Hy-MT4-7B --schemes w4a16 nvfp4 \
    --family hy-mt4 --architecture "hunyuan_v1_dense (dense)" --params 7B
uv run vllm-quant convert hy-mt4-7b --dry-run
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
`nn.Linear`. A `targets = "Linear"` recipe cannot see those.

`load_context = true` loads the model inside `llmcompressor.utils.load_context()`,
which linearizes the experts into `mlp.experts.<i>.{gate,up,down}_proj` Linear
modules that the recipe can quantize. After loading, every conversion checks
that no fused expert weights are left and stops with a one-line error otherwise,
before any calibration. The check is llm-compressor's own detection plus a scan
for 3-D `*_proj` parameters, the layout of transformers' standard fused-expert
classes (`hy_v3` among them):

- Fused experts that llm-compressor recognises would otherwise be linearized by
  `oneshot` after the load, announced only by a progress bar and a warning in
  the log file. No catalog output was built that way.
- Fused experts in a class llm-compressor has no converter for would otherwise
  stay in the original precision while the conversion reports success. Only the
  shape scan catches those. An expert layout with other parameter names is not
  detected: JetMoe (a 3-D `weight`) and DBRX (2-D `w1`/`v1`/`w2`) would still
  convert "successfully" with their experts unquantized.

Fused-expert recipes also use `pipeline = "sequential"` (layer-by-layer
onloading, so a 30B model fits on one GPU) and state
`moe_calibrate_all_experts = true` (every expert sees calibration data, not only
the popular ones). That is also llm-compressor 0.15's default, and vllm-quant only
forwards the value `true`, so a recipe cannot turn it off; the flag only makes
the `--dry-run` plan say it. (The MoE card templates mention it as fixed text.)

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

The profile mixes 12 `Helsinki-NLP/opus-100` language pairs (24 directions),
covering Germanic/Romance/Slavic/Turkic, CJK, Arabic (RTL), Devanagari, Thai (no
word spacing) and Vietnamese (diacritics). Each row is a **complete exchange in
the model's own chat format**: the translation instruction, then the reference
translation as the assistant turn, then the end-of-sequence token. At serving time
nearly every decode step happens in that assistant turn, so rows that stop at the
prompt would leave it uncalibrated.

Rows are sampled with a fixed seed across the whole split of a pinned dataset
revision, and within a language pair each sentence is used once, in one direction only. Rows that are not
a translation request are skipped: a blank side, a "translation" identical to its
source, a repeated sentence, a scraped page dump. Sizing is by **token budget**,
not sample count: 6144 rows (256 per direction) are ~395k tokens for the 7B
tokenizer and ~445k for the 30B-A3B one. `concatenate_data = true`
packs whole rows into `max_seq_length` blocks — every block starts at the start of
a request and no row is split — so calibration runs ~200 forward passes instead
of 6144.

`vllm-quant calibration <slug>` builds the exact set a conversion would use and
prints its size, the rows per direction and a few rendered rows. It needs the
tokenizer and the dataset only, no GPU:

```
$ vllm-quant calibration hy-mt3-7b --show 1
 source       Helsinki-NLP/opus-100 [train] · 12 pairs / 24 directions
 rows         6144 (6144 distinct)
 tokens       394564  (~64.2 per row)
 sequences    198 packed, up to 2048 tokens each
 directions   24 · 256 rows each
 rows hold    prompt + reference translation
 sha256       536bc0e5134c9464899f4bc54546ca6a5ab3bd168316a35dd279de2110079888
```

Every conversion writes that fingerprint and the recipe's calibration settings to
`calibration.json` next to the weights. When the calibration settings of the
recipe or profile change later, `vllm-quant list` shows the output as `stale`, and
neither `convert` (without `--force`) nor `card --write` nor `upload` will render
the new description onto the old weights. A run made with `--num-samples` or
`--max-seq-length` differs from the catalog on purpose and shows as `stale` too,
so keep those flags for experiments, not for anything that gets published.

A profile owns the data; a recipe may only override `num_samples`,
`max_seq_length` and `split`:

```toml
[calibration]
profile = "opus-100-translation"
num_samples = 4096          # cheaper, still ~260k tokens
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

[[calibration.pairs]]
config = "en-km"              # bidirectional by default

[[calibration.pairs]]
config = "en-my"
bidirectional = false
```

`include_reference = false` renders prompt-only rows that stop where generation
would start; the default (`true`) is what the catalog uses.

A plain local JSON/JSONL file works too — `path` instead of `dataset`
(`text_column`, or a `messages` column that is chat-template formatted
automatically). `path`, `dataset` and `profile` are mutually exclusive.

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
| `${command}` | the `vllm-quant convert ...` command that reproduces the output |

Everything else is copied through: `${UPPER_CASE}` shell variables, `$` and JSON
braces in deployment snippets are safe. An unknown *lowercase* placeholder is an
error, which catches typos. `vllm-quant card --write` skips models that were never
converted instead of creating empty output directories.

## Publishing

`vllm-quant upload` creates the repository if needed and pushes the output folder.
The target comes from `[cards.<scheme>] repo`:

```bash
vllm-quant upload hy-mt3-30b-a3b -s nvfp4              # -> afanasjev/Hy-MT3-30B-A3B-NVFP4
vllm-quant upload --all --namespace myfork             # retarget every converted output
vllm-quant upload hy-mt3-7b -s nvfp4 --private         # create the repo as private
vllm-quant upload hy-mt3-7b -s nvfp4 --revision exp1   # push to a branch
vllm-quant upload hy-mt3-7b -s nvfp4 --create-pr       # open a PR instead of pushing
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
