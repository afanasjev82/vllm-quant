# Haru-4B: quantizing a speech-to-speech model

[higurashi-ai/Haru-4B](https://huggingface.co/higurashi-ai/Haru-4B) is a full-duplex spoken dialogue
model: a Qwen3.5-4B text backbone (`lm.*`) plus audio projections, a MeanFlow head and a VibeVoice codec,
all in one `model.safetensors` with `model_type: "haru"`. vllm-quant's normal path cannot load it
(transformers has no `haru` class), and text calibration does not fit it (the language model's inputs are
text embeddings summed with audio latents). So this directory holds the scripts of a one-off run, outside
the catalog. They were written for a spike: they work, but they are not vllm-quant commands.

Published results (2026-11-30):

| Repo | What | Weights in vLLM | Time per 133 ms frame (GB10) | Text KL vs bf16 |
|---|---|---|---|---|
| [afanasjev/Haru-4B-W4A16-Marlin](https://huggingface.co/afanasjev/Haru-4B-W4A16-Marlin) | GPTQ INT4, group 128, layer 0 linear attention and layer 31 in bf16 | 5.42 GiB | 37 ms | 0.0079 |
| [afanasjev/Haru-4B-W8A16-Marlin](https://huggingface.co/afanasjev/Haru-4B-W8A16-Marlin) | RTN INT8, group 128 | 6.97 GiB | 42 ms | 0.0055 |
| base (bf16) | | 10.12 GiB | 66-67 ms | 0.0028 (fp32 vs bf16 floor) |

The model cards on the Hub carry the full method and numbers; `results/` has the raw files they were
generated from (`gate-results.json`, `live-<build>-s<seed>.json`).

## What was learned

- **Packaging works without patches.** Extract `lm.*` into a plain `Qwen3_5ForCausalLM` directory, quantize
  it with llm-compressor, rename back to `lm.*`, add the untouched audio tensors, and put the
  compressed-tensors `quantization_config` at the top of Haru's `config.json` (its `ignore` names stay in the
  `model.layers.*` namespace). vLLM-Omni 0.32 + the `haru_vllm` plugin load it with the Marlin kernel.
  Haru's PyTorch package and MLX app cannot (strict `load_state_dict`).
- **Text is not a proxy.** Data-free 4-bit RTN scored fine on text perplexity but broke the model live (text
  stream of fragments). Calibration must use the model's real inputs: `capture.py` records every
  `inputs_embeds` the bf16 PyTorch model receives during duplex sessions.
- **Two layers carry most of the 4-bit error:** layer 0's linear attention and layer 31.
- **AWQ fails, GPTQ is the choice.** With the same captured inputs and layer set, llm-compressor 0.15's
  `AWQModifier` followed by RTN gave KL 1.80 and followed by GPTQ 1.29 (`results/gate-awq.txt`), worse
  than plain RTN (1.02), while GPTQ alone gave 0.008. Not investigated; AWQ folds its scales into the
  offset norms, which is a likely suspect.
- **FP8 W8A8 fails** on these inputs (KL 0.85): quantizing activations of the summed speech+text embeddings
  costs too much. Weight-only INT8 is nearly lossless. NVFP4 was not tried: llm-compressor 0.15 has no
  fused-scale mapping for `in_proj_qkv` + `in_proj_z`, which vLLM fuses.
- **llm-compressor moves norm weights.** Qwen3.5 uses offset RMSNorms (`1 + w`); llm-compressor converts them
  for calibration and back, which in bf16 rounds 81 norm tensors by up to 0.016. Quantization never needs
  those changes, so `restore_unquantized.py` copies every unquantized tensor back from the base model, and
  `integrity.py` checks the result tensor by tensor before upload.

## Layout

Scripts live here; everything large lives in `$HARU_DIR` (default `models/haru-4b/`, git-ignored):

```
$HARU_DIR/
  Haru/        git clone https://github.com/higurashi-ai/Haru (commit 7fe6b766 was used)
  venv/        vllm==0.32.0 vllm-omni==0.32.0 + Haru's haru and haru_vllm packages (see below)
  fleurs/      google/fleurs dev audio for 9 languages (downloaded by hand, see capture.py)
  audio/       voice.wav, user_short.wav (LibriSpeech clips for the live sessions; kept)
  capture/     <lang>-<i>.pt: captured inputs_embeds of 72 sessions (kept, 410 MB; index 7 is held out)
  work/        lm-bf16 (extracted text model), lm-<build>, Haru-4B-<BUILD> (repacked), gate-results.json
  logs/
```

## Running it again

Two Python environments:

- vllm-quant's own `.venv` (llm-compressor 0.15, transformers 5.21) for extract / quantize / gate / upload.
- `$HARU_DIR/venv` for capture and serving: `uv venv --python 3.12 $HARU_DIR/venv`, then
  `uv pip install vllm==0.32.0 vllm-omni==0.32.0 triton 'transformers>=5.16' tokenizers safetensors huggingface-hub numpy scipy soundfile 'aiohttp>=3.10,<4'`
  and `uv pip install --no-deps -e $HARU_DIR/Haru/haru -e $HARU_DIR/Haru/haru_vllm`. `--no-deps` because
  haru's web-demo dependency `sphn` has no aarch64 wheel and fails to build; nothing used here needs it.

Steps (`SNAP` = the base model snapshot directory in the Hugging Face cache):

| Step | Command | Notes |
|---|---|---|
| Extract + RTN W4A16 (also writes `work/lm-bf16`) | `.venv/bin/python prep_w4a16.py $SNAP $HARU_DIR/work` | CPU, a minute |
| W8A16 / FP8 | `prep_w8a16.py`, `prep_fp8.py` (same arguments) | data-free |
| Capture | `$HARU_DIR/venv/bin/python capture.py $SNAP $HARU_DIR/fleurs $HARU_DIR/capture 8 768 [langs]` | GPU, ~100-150 ms per frame; two processes in parallel took about an hour |
| GPTQ | `.venv/bin/python gptq.py $SNAP $HARU_DIR/work $HARU_DIR/capture safe 128` | ~6 min; variants `all`, `mlp`, `safe` |
| AWQ | `awq.py ... awq-rtn` / `awq-gptq` | AWQ grid search is slow (well over an hour) and memory-hungry; run `watchdog.sh` next to it |
| Restore unquantized tensors | `restore_unquantized.py $SNAP <dir> lm.` (Haru layout) or `model.` (text dir) | always, before gate and upload |
| Replay check | `.venv/bin/python gate.py $SNAP $HARU_DIR/work $HARU_DIR/capture 7 fp32:lm-bf16 lm-<build> ...` | `fp32:lm-bf16` is the noise floor |
| Live sessions | `./live.sh <label> <checkpoint dir>` | vLLM-Omni on port 8100, three seeds, stops the server afterwards |
| Integrity | `.venv/bin/python integrity.py $SNAP <Haru-layout dir>` | must print OK |
| Cards, upload | `cards.py`, then `.venv/bin/python upload.py` | upload verifies LFS sha256 against the Hub |

`sens.py` (layer sensitivity on text) and `ppl.py` (text perplexity) are diagnostics.

## Gotchas

- Memory: the GB10's 128 GB is shared with the production vLLM stack. Keep fp32 replays and AWQ apart, and
  run `watchdog.sh` next to anything long.
- `pgrep -f` / `pkill -f` patterns match the shell that runs them when the pattern is in its own command line;
  match the process title (`^VLLM::StageEngine`) or a path prefix instead.
- Latency numbers are only comparable when nothing else is using the GPU (a parallel job doubled them).
