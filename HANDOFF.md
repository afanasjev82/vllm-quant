# HANDOFF — finish the multilingual reconversion of the Hy-MT checkpoints

Written 2026-11-28 06:10 (+02:00). Everything below is verified against the
running system unless explicitly marked **hypothesis**.

## Objective

Every checkpoint in `models/` must be re-quantized with the new **multilingual**
calibration (opus-100, 24 language directions) instead of the old English-chat
calibration, then re-uploaded to the Hugging Face Hub.

Total scope: 6 outputs (4 models × their declared schemes).

## State right now

Nothing is running. The queue script was paused deliberately; the GPU is idle.

| Output | Local weights | Calibration | On Hub |
|---|---|---|---|
| `Hy-MT2-7B-W4A16-Marlin` | ✅ 11-28 04:26 (fresh) | multilingual | ✅ pushed, hash-verified |
| `Hy-MT2-30B-A3B-W4A16-Marlin` | ❌ **11-21 08:12 (STALE)** | English chat | ✅ holds the stale weights |
| `Hy-MT3-7B-W4A16-Marlin` | ✅ 11-28 04:03 (fresh) | multilingual | ✅ pushed, hash-verified |
| `Hy-MT3-7B-NVFP4` | ✅ 11-28 04:10 (fresh) | multilingual | ✅ pushed, hash-verified |
| `Hy-MT3-30B-A3B-W4A16-Marlin` | — never built | — | — |
| `Hy-MT3-30B-A3B-NVFP4` | — never built | — | — |

So **3 of 6 are done**. The remaining work is the two 30B-A3B MoE models, plus
recovering the failed Hy-MT2-30B-A3B run.

Verify any time with:

```bash
cd /home/russel/projects/hy-quant
UV_NO_SYNC=1 uv run --no-sync hy-quant list
ls -la --time-style=+%m-%d_%H:%M models/*/model.safetensors   # 11-21 = stale
```

**`hy-quant list` says `converted` for Hy-MT2-30B-A3B right now — it is lying.**
The status column only checks that `model.safetensors` exists, so the stale Nov 21
checkpoint satisfies it. Trust the mtime, not the status, until that model has
been rebuilt.

## Why the 30B MoE conversion failed — OOM

The `Hy-MT2-30B-A3B-W4A16-Marlin` reconversion ran 04:26 → 06:05 and was **killed
by the kernel OOM killer at layer 41 of 48**, after ~1h38m. Evidence:

```
dmesg: Out of memory: Killed process 3209124 (hy-quant)
       total-vm:123696056kB, anon-rss:60347348kB
systemd: Failed with result 'oom-kill'
```

`anon-rss: 60.3 GB` is almost exactly the bf16 size of the 30B model, i.e. the
process was holding the full CPU-resident model (`device_map = "none"`) when it
needed its calibration working set on top.

Contributors, in order of confidence:

1. **60 GB of bf16 weights held in anonymous RAM.** Confirmed by the RSS figure.
   The machine has 121 GB total; at OOM time ~48 GB was already in use by other
   processes, leaving too little headroom.
2. **2× larger per-sequence activations than the original successful run.**
   The old (Nov 21) run used 256 individual ~1116-token samples. The new profile
   uses `concatenate_data = true` at `max_seq_length = 2048`, so the sequential
   pipeline caches 143 sequences of 2048 tokens. **Hypothesis** that this is the
   decisive delta — the earlier run succeeded on the same hardware with the same
   model, and token *count* is nearly identical (286k vs 293k), so the difference
   is per-sequence length, not total data.
3. Per-layer GPTQ Hessians for 128 experts (~4–5 GB). `GPTQModifier` does free
   them per module (`base.py:387`), so this is a steady-state cost, not a leak.

Not the cause: the calibration row count, and `moe_calibrate_all_experts` (that
was already the llm-compressor default in the successful Nov 21 run).

## Recommended remediation

Free RAM first — **this alone may be enough**:

```bash
free -g      # want >= 100 GB available before starting a 30B job
```

Close other memory consumers (editors/LSPs, browsers, leftover `tail -f`).

If it still OOMs, lower the per-sequence activation footprint. `max_seq_length`
only affects calibration; with opus-100 rows at ~37 tokens, packing to 512
preserves the token budget with 4× shorter sequences (measured):

| `max_seq_length` | packed sequences | tokens |
|---|---|---|
| 2048 | 143 | 293k |
| 512 | 586 | 300k |

Override per run without touching the recipe:

```bash
UV_NO_SYNC=1 uv run --no-sync hy-quant convert hy-mt3-30b-a3b -s w4a16 \
    --force --max-seq-length 512 --num-samples 8192
```

Last resort, if RAM is still insufficient: disk offload. llm-compressor supports
`device_map="auto_offload"` + `offload_folder` + `max_memory` (see its
"Kimi-K2.6 NVFP4" docs). This is **not implemented** in this repo — the CLI's
`--device-map auto_offload` passes no `offload_folder`, so it would need a small
change in `_load_model()` in `src/hy_quant/quantize.py`. Do not attempt this
unless the cheaper options fail.

## Remaining work, in order

Run one job at a time — the GPU is exclusive. Rough timings observed on this box
(GB10, cu132): 7B W4A16 ≈ 17 min, 7B NVFP4 ≈ 7 min, 30B-A3B ≈ 1.5–3 h.

```bash
cd /home/russel/projects/hy-quant

# 1) Recover Hy-MT2-30B-A3B (the OOM victim). Watch memory during the run.
UV_NO_SYNC=1 uv run --no-sync hy-quant convert hy-mt2-30b-a3b -s w4a16 \
    --force --max-seq-length 512
UV_NO_SYNC=1 uv run --no-sync hy-quant upload  hy-mt2-30b-a3b -s w4a16

# 2) Hy-MT3-30B-A3B W4A16 (usable on any NVIDIA card)
UV_NO_SYNC=1 uv run --no-sync hy-quant convert hy-mt3-30b-a3b -s w4a16 \
    --force --max-seq-length 512
UV_NO_SYNC=1 uv run --no-sync hy-quant upload  hy-mt3-30b-a3b -s w4a16

# 3) Hy-MT3-30B-A3B NVFP4 (Blackwell only; runs after W4A16 so the broadly
#    usable variant is published first)
UV_NO_SYNC=1 uv run --no-sync hy-quant convert hy-mt3-30b-a3b -s nvfp4 \
    --force --max-seq-length 512
UV_NO_SYNC=1 uv run --no-sync hy-quant upload  hy-mt3-30b-a3b -s nvfp4
```

Then `hy-quant list` should show all 6 converted, and:

```bash
UV_NO_SYNC=1 uv run --no-sync hy-quant upload --all --dry-run   # all should be no-ops
```

## Gotchas that already bit us

- **`hy-quant` is not on `PATH`.** Use `UV_NO_SYNC=1 uv run --no-sync hy-quant …`
  or `.venv/bin/hy-quant …`. A bare `hy-quant` exits 127.
- **Do not trust `$?` inside `$(date)` in a queue script.** The previous queue
  reported `exit=0` for the OOM-killed job because `echo "… $(date) exit=$?"`
  expands `$(date)` first, so `$?` was *date's* status. Capture the exit code in
  a variable on its own line.
- **`convert` skips an existing output.** Always pass `--force` when re-quantizing.
  A skipped run still refreshes `README.md`, which makes it look like it worked —
  check the weights' mtime.
- **Check `models/*.log` after every run.** llm-compressor's console output is
  suppressed to ERROR; the per-output log (e.g.
  `models/Hy-MT3-30B-A3B-W4A16-Marlin.log`) has the real detail.
- **Upload change detection compares LFS `sha256`** (commit `9640375`). A
  reconversion keeps file sizes identical, so before that fix any re-upload would
  have been silently skipped. If an upload says "already matches", verify the
  remote hash rather than trusting it.
- **`HF_TOKEN`** comes from `.env` (git-ignored) or the environment.
  `upload --dry-run` prints the resolved repo, file count, size and a redacted
  token — use it before any real push.
- **`models/` is git-ignored.** Never commit weights; the repo holds only
  `catalog/`, `calibration/`, `src/` and docs.

## Facts worth not rediscovering

- Both 30B MoE recipes need `load_context = true` so llm-compressor linearizes the
  fused 3-D expert weights; the pipeline aborts if any fused MoE module survives
  (`_assert_experts_linearized`). Without it a conversion "succeeds" while leaving
  every expert in bfloat16.
- `hy_v3` = Hy-MT2/Hy-MT3-30B-A3B; `hunyuan_v1_dense` = the 7B models. Both are
  native in transformers ≥ 5.6.
- Calibration is a shared profile: `calibration/profiles/opus-100-translation.toml`
  (12 pairs → 24 directions, 8192 rows, ~300k tokens). Recipes reference it with
  `[calibration] profile = "opus-100-translation"` and may override only
  `num_samples` / `max_seq_length` / `split`.
- Packed datasets are consumed whole: `num_calibration_samples=None`
  (commit `da47961`). Omitting the argument let llm-compressor's default of 512
  silently truncate the set.

## Before declaring done

- [ ] All 6 outputs `converted` in `hy-quant list`.
- [ ] Every `model.safetensors` mtime is from today (11-28), none from 11-21.
- [ ] Each output dir has a `README.md` mentioning `opus-100` and the 24 directions.
- [ ] `hy-quant upload --all --dry-run` reports every repo as already matching.
- [ ] `git status` clean; changes committed with `fix(...)` / `feat(...)` messages.

## Reference

- Skills (loaded automatically in this workspace): `.github/skills/add-model`,
  `.github/skills/write-model-card`.
- README sections "Choosing settings for the hardware" and "Calibration" explain
  the scheme/hardware fit and the profile design.
- Session note with the original queue plan: `/memories/session/hy-quant-reconvert-queue.md`.
