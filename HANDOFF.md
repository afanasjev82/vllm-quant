# HANDOFF — all six Hy-MT checkpoints rebuilt with the prompt + reference calibration

Closed 2026-11-28 13:30 (+02:00). Nothing is in flight. This file records what was
done and the facts worth keeping for the next conversion.

## Result

Every checkpoint was re-quantized with the current calibration profile (a row is a
complete exchange: translation instruction + reference translation as the
assistant turn + end-of-sequence token, sampled across the whole split) and
uploaded. Each Hub repo matches its local output by LFS `sha256`.

| Output | Hub commit | Quantization time |
|---|---|---|
| `afanasjev/Hy-MT3-7B-NVFP4` | `1744207b` | 7 min |
| `afanasjev/Hy-MT3-7B-W4A16-Marlin` | `0b90b43f` | 18 min |
| `afanasjev/Hy-MT2-7B-W4A16-Marlin` | `7ded21dd` | 19 min |
| `afanasjev/Hy-MT2-30B-A3B-W4A16-Marlin` | `a1868489` | 1 h 51 min |
| `afanasjev/Hy-MT3-30B-A3B-W4A16-Marlin` (new repo) | `57c1c680` | 1 h 53 min |
| `afanasjev/Hy-MT3-30B-A3B-NVFP4` (new repo) | `590961cc` | 47 min |

`hy-quant list` is the source of truth for local state. It reports `stale` for
weights whose `calibration.json` is missing or does not match the recipe.

```bash
cd /home/russel/projects/hy-quant
.venv/bin/hy-quant --no-color list
.venv/bin/hy-quant upload --all        # uploads only what differs from the Hub
```

The run's queue log is `models/reconvert-chain.log` (git-ignored).

## The calibration set

```bash
.venv/bin/hy-quant calibration hy-mt3-7b        # tokenizer only, no GPU
```

| Tokenizer family | Rows | Tokens | Packed sequences (2048) | sha256 of rendered rows |
|---|---|---|---|---|
| 7B (`hunyuan_v1_dense`) | 6144 | 394,564 | 198 | `536bc0e5…0079888` |
| 30B-A3B (`hy_v3`) | 6144 | 444,533 | 223 | `f9299cf7…c58e6be0` |

256 rows per direction × 24 directions. hy-quant tokenizes and packs the rows
itself (whole rows, every block starts at a request) and hands llm-compressor an
`input_ids` dataset with `num_calibration_samples=None`. Do **not** pass
`--num-samples` or `--max-seq-length` for anything that gets uploaded: the card's
"Reproduce" command does not carry overrides.

## Memory: why the 30B run was OOM-killed, and what a 30B job needs

An earlier attempt on 2026-11-28 (04:26 → 06:05, before the queue recorded above)
at `Hy-MT2-30B-A3B-W4A16-Marlin` was killed by the kernel OOM
killer at layer 41 of 48. It was a capacity problem, not a leak and not sequence
length:

- A 30B-A3B conversion grows by about 1.4 GiB per layer and peaks near **93 GiB**
  (used + swap). The successful Nov 21 run shows the same curve; it fit because
  everything else on the machine held about 12 GiB.
- At the time of the kill the smartech-translate vLLM stack was up and held roughly
  40 GiB of unified memory. With the stack down, all three 30B jobs on 2026-11-28
  ran to completion. `MemAvailable` at exit was 107–108 GiB after the two W4A16
  jobs and 86 GiB after the NVFP4 job, so re-check the preflight before chaining
  another 30B job. Stop
  the stack (`./stop.sh` in smartech-translate) before a 30B job and start it
  again afterwards.
- `--max-seq-length 512` does not help: the activation cache scales with total
  tokens (about 2 GB either way). Run at the recipe default of 2048.
- On Nov 21 this machine twice hung and rebooted under memory exhaustion instead
  of OOM-killing. Run a watchdog for every 30B job: abort `hy-quant` when
  `MemAvailable` drops below 6 GiB.

Preflight for a 30B job: `MemAvailable` ≥ 100 GiB and no vLLM container.

```bash
awk '/MemAvailable/{printf "%.0f GiB\n",$2/1048576}' /proc/meminfo
docker ps --format '{{.Names}}' | grep -Ei 'vllm|ltengine'    # must print nothing
```

Not tried, only if the footprint must come down later: `layerwise_compression=True`
in `_oneshot_kwargs` (test on a 7B model first).

## Running a job by hand

```bash
cd /home/russel/projects/hy-quant
.venv/bin/hy-quant convert hy-mt2-30b-a3b -s w4a16 --force
.venv/bin/hy-quant upload  hy-mt2-30b-a3b -s w4a16 --dry-run     # then without --dry-run
```

After each convert: the output's `calibration.json` exists, `hy-quant list` says
`converted`, and `models/<name>.log` has no WARNING about a sample count.

## Gotchas

- **`hy-quant` is not on `PATH`.** Use `.venv/bin/hy-quant …`.
- **Do not trust `$?` inside `$(date)` in a queue script.** Capture the exit code
  in a variable on its own line.
- **`convert` skips an existing output.** Pass `--force` when re-quantizing. A
  stale output is skipped with its card left untouched.
- **Check `models/*.log` after every run.** llm-compressor's console output is
  suppressed to ERROR; the per-output log has the detail. The log appends across
  runs — look at the timestamps.
- **Upload change detection compares LFS `sha256`** (commit `9640375`).
- **`HF_TOKEN`** comes from `.env` (git-ignored) or the environment.
- **`models/` is git-ignored.**
- A VS Code black formatter (line length 88) is attached to this venv; the repo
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
  a "Linearizing experts" progress bar). hy-quant stops before that path is taken.
- llm-compressor 0.15's `oneshot` defaults `moe_calibrate_all_experts` to true, and
  hy-quant forwards the argument only when the recipe sets it to true. Neither
  leaving the flag out nor writing `false` turns all-expert calibration off.
- `load_context` leaves its weight-name mapping registered for the model type.
  A plain `from_pretrained` of a `hy_v3` checkpoint later in the same process
  loads randomly initialised experts (transformers prints a LOAD REPORT with
  MISSING keys, nothing fails). Use a fresh process for an unquantized baseline.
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

## Checks that closed this run

- `hy-quant list`: 6/6 `converted`, none `stale`.
- Every output has `calibration.json` with the sha256 from the table above.
- Every `README.md` says "6144 multilingual sentence pairs".
- `hy-quant upload --all` reports every repo as already matching (`--dry-run`
  does not compare with the Hub; a plain run uploads only what differs).
- smartech-translate vLLM stack is back up, serving `afanasjev/Hy-MT3-7B-NVFP4`
  at Hub commit `1744207b`.
