# HANDOFF — vllm-quant (formerly hy-quant)

Updated 2026-11-30. This file records the state of the project and the facts worth
keeping for the next conversion.

## State

- **Renamed** on 2026-11-30 from `hy-quant` to `vllm-quant`: folder
  `/home/russel/projects/vllm-quant`, CLI `vllm-quant`, package `vllm_quant`, settings
  `VLLM_QUANT_*` (were `HY_QUANT_*`), Docker wrapper `./vq` (was `./hq`), job containers
  `vq-…`, image `vllm-quant:latest`. The catalog grew past Hy-MT (see `experiments/`).
- **Docker is the default way to run it** (README, "Running in Docker"): only Docker
  and the NVIDIA container toolkit on the host. Validated 2026-11-30 with a real
  `./start.sh convert hy-mt3-7b -s w4a16` (GPU, about 20 min): same calibration fingerprint as
  the published build, 88.7% identical 4-bit codes (GPTQ is not bit-reproducible on GPU) and
  perplexity 12.06 against 12.24 for the published build (bf16 11.84) on 160 opus-100
  validation pairs. The native `.venv` still works
  (`uv sync --locked`) and was rebuilt after the rename.
- **Local outputs were deleted** on 2026-11-30 after every one was hash-checked against
  its Hub repo, so `vllm-quant list` reports all six as `missing`. That is expected; the
  Hub is the copy of record. `models/` keeps the logs, the 2026-11-28 queue scripts
  (`chain*.sh`, written for the old name and paths) and `haru-4b/` (captured inputs for
  the Haru experiment).
- **Remote:** https://github.com/afanasjev82/vllm-quant (public, `origin`, branch `master`).

## Published checkpoints

| Repo | Weights commit | Quantization time | Notes |
|---|---|---|---|
| `afanasjev/Hy-MT3-7B-NVFP4` | `1744207b` | 7 min | served by smartech-translate on the GB10 |
| `afanasjev/Hy-MT3-7B-W4A16-Marlin` | `0b90b43f` | 18 min | |
| `afanasjev/Hy-MT2-7B-W4A16-Marlin` | `7ded21dd` | 19 min | |
| `afanasjev/Hy-MT2-30B-A3B-W4A16-Marlin` | `a1868489` | 1 h 51 min | |
| `afanasjev/Hy-MT3-30B-A3B-W4A16-Marlin` | `57c1c680` | 1 h 53 min | |
| `afanasjev/Hy-MT3-30B-A3B-NVFP4` | `590961cc` | 47 min | |
| `afanasjev/Haru-4B-W4A16-Marlin` | `10b336bd` | 6 min (GPTQ) | `experiments/haru-4b/` |
| `afanasjev/Haru-4B-W8A16-Marlin` | `b843966b` | 1 min (RTN) | `experiments/haru-4b/` |

The Hy-MT checkpoints use the current calibration profile (a row is a complete
exchange: translation instruction + reference translation as the assistant turn +
end-of-sequence token, sampled across the whole split).

## Running a job

```bash
cd /home/russel/projects/vllm-quant
./vq list                                          # foreground, throwaway container
./vq convert hy-mt3-7b -s w4a16 --dry-run
./start.sh convert hy-mt3-7b -s w4a16 --force      # detached job, preflight + watchdog, logs/<name>.log
./logs.sh -f                                       # follow the newest job
./status.sh ; ./stop.sh <name> ; ./stop.sh --prune
./vq upload hy-mt3-7b -s w4a16 --dry-run           # then without --dry-run (token from .env)
```

Native alternative: `.venv/bin/vllm-quant <same arguments>`.

After each convert: the output's `calibration.json` exists, `vllm-quant list` says
`converted`, and `models/<name>.log` has no WARNING about a sample count.

## The calibration set

```bash
./vq --cpu calibration hy-mt3-7b        # tokenizer only, no GPU
```

| Tokenizer family | Rows | Tokens | Packed sequences (2048) | sha256 of rendered rows |
|---|---|---|---|---|
| 7B (`hunyuan_v1_dense`) | 6144 | 394,564 | 198 | `536bc0e5…0079888` |
| 30B-A3B (`hy_v3`) | 6144 | 444,533 | 223 | `f9299cf7…c58e6be0` |

256 rows per direction × 24 directions. vllm-quant tokenizes and packs the rows
itself (whole rows, every block starts at a request) and hands llm-compressor an
`input_ids` dataset with `num_calibration_samples=None`. Do **not** pass
`--num-samples` or `--max-seq-length` for anything that gets uploaded: the card's
"Reproduce" command does not carry overrides.

## Memory: what a 30B job needs

An attempt on 2026-11-28 at `Hy-MT2-30B-A3B-W4A16-Marlin` was killed by the kernel OOM
killer at layer 41 of 48. It was a capacity problem, not a leak and not sequence
length:

- A 30B-A3B conversion grows by about 1.4 GiB per layer and peaks near **93 GiB**
  (used + swap).
- The smartech-translate vLLM stack holds roughly 30–40 GiB of unified memory. With the
  stack down, all three 30B jobs on 2026-11-28 ran to completion. `MemAvailable` at
  exit was 107–108 GiB after the two W4A16 jobs and 86 GiB after the NVFP4 job.
- `--max-seq-length 512` does not help: the activation cache scales with total
  tokens (about 2 GB either way). Run at the recipe default of 2048.
- On Nov 21 this machine twice hung and rebooted under memory exhaustion instead
  of OOM-killing. On 2026-11-30 two parallel fp32 replays (18 GB each) next to a GPU job
  filled swap; nothing crashed, but keep heavy jobs apart.

`./start.sh convert` enforces this: for a 30B recipe it requires `MemAvailable` ≥ 100 GiB
and no vLLM container (it never stops other stacks; stop smartech-translate yourself
with its own `./stop.sh` and start it again afterwards), ≥ 40 GiB otherwise, and it
runs a watchdog that interrupts the job below 6 GiB. GPU memory is not charged to the
container's cgroup, so a Docker memory limit is no protection.

Not tried, only if the footprint must come down later: `layerwise_compression=True`
in `_oneshot_kwargs` (test on a 7B model first).

## Gotchas

- **Do not trust `$?` inside `$(date)` in a queue script.** Capture the exit code
  in a variable on its own line.
- **`pgrep -f` / `pkill -f` match their own shell** when the pattern is part of that
  shell's command line. Match a process title or path prefix instead.
- **`convert` skips an existing output.** Pass `--force` when re-quantizing. A
  stale output is skipped with its card left untouched.
- **Check `models/*.log` after every run.** llm-compressor's console output is
  suppressed to ERROR; the per-output log has the detail. The log appends across
  runs — look at the timestamps.
- **Upload change detection compares LFS `sha256`** (commit `9640375`).
- **`HF_TOKEN`** comes from `.env` (git-ignored) or the environment. In Docker it is
  passed only to `upload`/`publish`, as a mounted file. Keep `.env` at mode 600.
- **`models/`, `logs/` and `.cache/` are git-ignored.**
- A VS Code black formatter (line length 88) may be attached to the venv; the repo
  uses ruff at 120 columns. Do not commit its reflows.

## Facts worth not rediscovering

- Both 30B MoE recipes need `load_context = true` so llm-compressor linearizes the
  fused 3-D expert weights. Every conversion stops right after the model load when
  fused expert weights are left, whatever the recipe's `[quant]` settings (before
  2026-11-28 only recipes with `moe_calibrate_all_experts = true` were checked).
  The check is llm-compressor's detection plus a scan for 3-D `*_proj` parameters;
  fused layouts with other names (JetMoe's 3-D `weight`, DBRX's `w1`/`v1`/`w2`) pass it.
- llm-compressor 0.15's `oneshot` linearizes fused experts it recognises by itself
  when the model was loaded without `load_context` (a warning in the log file and
  a "Linearizing experts" progress bar). vllm-quant stops before that path is taken.
- llm-compressor 0.15's `oneshot` defaults `moe_calibrate_all_experts` to true, and
  vllm-quant forwards the argument only when the recipe sets it to true. Neither
  leaving the flag out nor writing `false` turns all-expert calibration off.
- `load_context` leaves its weight-name mapping registered for the model type.
  A plain `from_pretrained` of a `hy_v3` checkpoint later in the same process
  loads randomly initialised experts (transformers prints a LOAD REPORT with
  MISSING keys, nothing fails). Use a fresh process for an unquantized baseline.
- llm-compressor converts offset RMSNorms (`1 + w`: Gemma, Qwen3.5/Qwen3-Next) for
  calibration and back, which in bf16 moves the norm weights slightly (81 tensors by
  up to 0.016 on Haru-4B). Hy-MT's norms are not of that type. For such models, copy
  the unquantized tensors back from the base model before uploading
  (`experiments/haru-4b/restore_unquantized.py`, checked by `integrity.py`).
- AWQ (llm-compressor 0.15, `AWQModifier` + RTN or + GPTQ) broke Haru-4B's Qwen3.5
  backbone (KL against bf16 1.3–1.8, worse than plain RTN), where GPTQ alone gave
  0.008. Not investigated further; suspect the offset norms or the linear-attention
  mappings.
- `hy_v3` = Hy-MT2/Hy-MT3-30B-A3B; `hunyuan_v1_dense` = the 7B models. The two
  families have different tokenizers and chat templates; the hy_v3 template only
  writes the end-of-sequence token in training mode, so `calibration.render_row`
  appends it.
- No Hy-MT checkpoint ships MTP weights, and vLLM rejects Hy-MT2/3-1.8B as a draft
  model (vocabulary size mismatch), so speculative decoding stays off.
- There is no translation-quality benchmark in the repo. A throwaway 96-sentence
  comparison (`models/mt_eval.py`, git-ignored; results in
  `models/reconvert-chain.log`) gave chrF against the reference of 44.43 for
  unquantized Hy-MT3-7B, 44.51 for its W4A16 output and 45.48 for its NVFP4
  output; the previous prompt-only calibration gave 44.26 and 44.88. That is no
  regression and no measurable gain. The 30B outputs were not measured.
