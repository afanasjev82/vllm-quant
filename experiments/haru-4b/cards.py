"""Write README.md, LICENSE and NOTICE into the two checkpoints to be published."""

import json
import os
import shutil
from pathlib import Path

HARU_DIR = Path(os.environ.get("HARU_DIR", Path(__file__).resolve().parents[2] / "models" / "haru-4b"))
S = HARU_DIR
gate = json.load(open(S / "work" / "gate-results.json"))
LANG = {"cmn_hans_cn": "Chinese (Mandarin)", "de_de": "German", "en_us": "English", "es_419": "Spanish",
        "fr_fr": "French", "ja_jp": "Japanese", "ko_kr": "Korean", "pt_br": "Portuguese", "ru_ru": "Russian"}


def pct(x):
    return f"{100 * x:.1f}%"


def pct2(x):
    return f"{100 * x:.2f}%"


def live(label):
    rows = []
    for seed in (1234, 7, 99):
        d = json.load(open(S / f"live-{label}-s{seed}.json"))
        timing = S / f"live-{label}-s{seed}.prefix.json"  # first run, GPU not shared with a quantization job
        t = json.load(open(timing)) if timing.exists() else d
        text = " ".join(d["text"].split())
        rows.append((seed, t["latency_ms_p50"], t["latency_ms_p95"], text[:140] + ("…" if len(text) > 140 else "")))
    return rows


def comparison(this):
    order = [
        ("fp32:lm-bf16", "bf16 vs fp32 (measurement floor)", "—"),
        ("lm-w8a16", "W8A16, round-to-nearest (afanasjev/Haru-4B-W8A16-Marlin)", "6.55 GiB"),
        ("lm-gptq-safe-g128", "W4A16 GPTQ, layer 0 linear attn + layer 31 in bf16 (afanasjev/Haru-4B-W4A16-Marlin)", "5.09 GiB"),
        ("lm-gptq-mlp-g128", "W4A16 GPTQ, MLP only", "6.69 GiB"),
        ("lm-gptq-all-g128", "W4A16 GPTQ, every layer", "4.89 GiB"),
        ("lm-fp8", "FP8 W8A8 (dynamic per-token activations)", "6.50 GiB"),
        ("lm-w4a16", "W4A16 round-to-nearest, no calibration", "5.09 GiB"),
    ]
    lines = ["| Build | File size | Text KL vs bf16 | Text top-1 agreement | Frame-kind agreement | PAD/EOP agreement | Audio-latent rel. L2 |",
             "|---|---|---|---|---|---|---|"]
    for key, label, size in order:
        m = gate[key]["mean"]
        cells = [f"{m['kl']:.4f}", pct(m["top1"]), pct(m["stream"]), pct2(m["eop_pad"]), f"{m['latent']:.3f}"]
        if key == this:
            label, size, cells = f"**{label}**", f"**{size}**", [f"**{c}**" for c in cells]
        lines.append(f"| {label} | {size} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def per_language(this):
    lines = ["| Held-out session | KL (this) | KL (floor) | Top-1 (this) | PAD/EOP (this) | Latent L2 (this) | Latent L2 (floor) |",
             "|---|---|---|---|---|---|---|"]
    for sess, v in gate[this]["per_session"].items():
        f = gate["fp32:lm-bf16"]["per_session"][sess]
        lines.append(f"| {LANG[sess.rsplit('-', 1)[0]]} | {v['kl']:.4f} | {f['kl']:.4f} | {pct(v['top1'])} | "
                     f"{pct2(v['eop_pad'])} | {v['latent']:.3f} | {f['latent']:.3f} |")
    return "\n".join(lines)


def live_table(label, mem):
    lines = ["| Build | Weights in GPU memory | Seed | Median per frame | p95 | Start of the model's text stream |",
             "|---|---|---|---|---|---|"]
    for name, lab, m in (("bf16 (higurashi-ai/Haru-4B)", "bf16", "10.12 GiB"), ("**This checkpoint**", label, f"**{mem}**")):
        for seed, p50, p95, text in live(lab):
            lines.append(f"| {name} | {m} | {seed} | {p50:.1f} ms | {p95:.1f} ms | {text} |")
    return "\n".join(lines)


COMMON_ARCH = """## Base model in brief

[Haru-4B](https://huggingface.co/higurashi-ai/Haru-4B) is a full-duplex spoken dialogue model: every 133 ms
(7.5 Hz) it takes one frame of the user's audio and produces one frame of its own audio and text. Its 5.27 B
parameters are:

| Part | Parameters | In this checkpoint |
|---|---|---|
| Language model `lm.*`: Qwen3.5-4B text backbone, 32 layers (3 Gated DeltaNet linear-attention layers per full-attention layer), hidden size 2560, tied 248,320-token embedding | 4,206 M (2,810 M in Linear layers, 636 M embedding) | {lm_state} |
| MeanFlow audio head `head.*` | 363 M | bf16, unchanged |
| VibeVoice acoustic codec `codec.*` (24 kHz, 3200 samples per latent) | 687 M | bf16, unchanged |
| Audio input projections `model_audio_proj.*`, `user_audio_proj.*` | 13 M | bf16, unchanged |

At 7.5 frames per second with one request per conversation, serving is bound by reading the weights, so fewer
weight bytes mean less time per frame."""

FILES = """## Files

| File | Contents |
|---|---|
| `model.safetensors` | All weights in Haru's layout (`lm.*` with packed INT{bits} tensors `weight_packed` / `weight_scale` / `weight_shape` for quantized layers; everything else as in the base model) |
| `config.json` | The base model's `config.json` plus a top-level compressed-tensors `quantization_config` |
| `tokenizer.json`, `tokenizer_config.json` | Unchanged from the base model |
| `LICENSE`, `NOTICE` | Apache 2.0, and the attributions for the base model and the codec weights |"""

SERVE = """## Serving with vLLM-Omni

The checkpoint loads through Haru's vLLM-Omni plugin
([`haru_vllm`](https://github.com/higurashi-ai/Haru/tree/main/haru_vllm)), unmodified. vLLM reads the top-level
`quantization_config`, maps `lm.*` to its Qwen3.5 model and runs the quantized Linear layers with the Marlin
mixed-precision kernel (`CompressedTensorsWNA16`); the audio parts run in bf16 as usual.

```bash
pip install vllm==0.32.0 vllm-omni==0.32.0
git clone https://github.com/higurashi-ai/Haru && cd Haru
pip install -e ./haru -e ./haru_vllm   # on aarch64 (DGX Spark): pip install --no-deps -e ./haru, then its other dependencies;
                                       # its web-demo dependency sphn has no aarch64 wheel and fails to build

vllm serve {repo} --omni --deploy-config "$(python -m haru_vllm.deploy)"
```

- Tested with vLLM 0.32.0 and vLLM-Omni 0.32.0 (the versions the plugin is tested with) on an NVIDIA DGX Spark
  (GB10, sm_121) using the PyPI wheels. Marlin runs on any NVIDIA GPU from Ampere on.
- The bundled deploy config reserves an 8 GiB KV cache for two sessions; copy and edit it to change that (the
  measurements below used one session and a 2 GiB cache).
- The endpoint is the plugin's realtime duplex WebSocket (`/v1/realtime?duplex=1`); see its README for the protocol.

**Not loadable** by Haru's PyTorch package (`HaruModel.from_pretrained`, the web demo, `haru-inference`), which
loads weights with a strict `load_state_dict`, or by the MLX app. Use the base model there."""

CALIB_GPTQ = """## Calibration data

The language model never sees plain text in use: each frame's input is the sum of a text embedding and two
projected audio latents, after a prompt of a character card and a voice reference. Text calibration data would
therefore miss the activations that matter, so the calibration set was recorded from the model itself:

1. The bf16 PyTorch `HaruModel` (haru 0.1.1) ran 72 full-duplex sessions, frame by frame, with the model's own
   text tokens and audio latents fed back exactly as in real use.
2. Every `inputs_embeds` the language model received was captured: the prompt (character card + voice reference)
   and then 768 frames (102 s) of conversation.
3. Speech came from [google/fleurs](https://huggingface.co/datasets/google/fleurs), dev split (CC BY 4.0):
   8 sessions in each of English, Spanish, Portuguese, German, French, Chinese, Japanese, Russian and Korean. The
   user stream is FLEURS utterances of that language separated by 3-6 s of silence; the model's voice reference
   is another FLEURS clip of the same language (8 s or more); the character card is Haru's bundled card for that
   language.
4. 63 sessions (73,182 positions, up to 1,299 per sequence) calibrate; one session per language is held out for
   the checks below.

No audio and no captured activations are included in this repository."""

CALIB_W8 = """## Calibration data

None: 8-bit round-to-nearest needs no calibration. The checks below use the held-out sessions of the
[W4A16 build](https://huggingface.co/afanasjev/Haru-4B-W4A16-Marlin): 9 full-duplex sessions (one per language:
English, Spanish, Portuguese, German, French, Chinese, Japanese, Russian, Korean) recorded from the bf16 PyTorch
model with [google/fleurs](https://huggingface.co/datasets/google/fleurs) speech (dev split, CC BY 4.0) as the
user and the voice reference, 768 frames each, the model's own outputs fed back as in real use."""

METRICS = """## Quality: teacher-forced replay

The recorded inputs of the 9 held-out sessions are replayed through the bf16 language model and through each
quantized build (dequantized in transformers), and the outputs are compared at every frame:

- **Text KL vs bf16**: mean KL divergence of the next-token distribution, bf16 to quantized.
- **Text top-1 agreement**: same most likely text token.
- **Frame-kind agreement**: same kind of most likely token: PAD (keep listening), EOP (start speaking) or a word.
- **PAD/EOP agreement**: same sign of the EOP-minus-PAD logit margin in fp32, the turn-taking decision Haru
  computes in fp32 because it is so close.
- **Audio-latent rel. L2**: relative L2 distance of the next audio latent from the (unquantized) MeanFlow head with
  fixed noise and guidance 1.5.

The first row runs the same comparison between bf16 and fp32 inference of the unquantized model: differences at
that level are numerical noise, not quantization. Because each step starts from the bf16 trajectory, this measures
per-step drift, not how a whole conversation evolves; the live sessions below cover that, briefly.

{comparison}

Per language, for this checkpoint:

{per_language}"""

LIVE = """## Speed and live behaviour

Measured through vLLM-Omni 0.32 on an NVIDIA DGX Spark (GB10, 128 GB unified memory), one session, a 30 s
scripted conversation (a 1 s pause, one 5.6 s English user utterance from LibriSpeech, then silence; English
character card; voice reference from LibriSpeech, CC BY 4.0) with three sampling seeds. Another vLLM server shared
the GPU during the runs. Time per frame is the server's full step for one 133 ms frame (language model, audio head
and codec), as seen by the client.

{live}

Same seed does not mean the same conversation: sampling diverges as soon as one token differs. In every run the
model introduced itself coherently from its character card, as the bf16 model does.{live_note}"""

LIMITS = """## Limitations

- Haru-4B is a pretrained base model released for research; everything its card says applies here. It is not a
  reliable source of facts and does not follow instructions like an assistant.
- The evidence is small: 9 held-out sessions, 3 live seeds per build, one GPU type, one session at a time. Not
  measured: listening tests, speech recognition on the generated audio, turn-taking latency, interruptions, long
  conversations, concurrent sessions, other GPUs. Treat this as a lab build.
- Only use voices you have the right to use."""

REPRO = """## How it was made

The scripts are in [`experiments/haru-4b`](https://github.com/afanasjev82/vllm-quant/tree/master/experiments/haru-4b)
of [vllm-quant](https://github.com/afanasjev82/vllm-quant), with a README that walks through every step.

Tools: llm-compressor 0.15.0, compressed-tensors, transformers 5.21, PyTorch; haru 0.1.1 for the session capture.

1. **Extract** the `lm.*` tensors of the base model into a plain `Qwen3_5ForCausalLM` checkpoint (keys renamed
   `lm.` → `model.`, config from the `lm` section of Haru's `config.json`, embedding tied to the output head).
{steps}
4. **Repack** into Haru's layout: rename `model.` → `lm.`, drop the tied `lm_head`, add the audio tensors of the base
   model unchanged, and copy its `config.json` with the compressed-tensors `quantization_config` added at the top
   level (names in `ignore` stay in vLLM's `model.layers.*` namespace, which the plugin maps `lm.` to)."""

LICENSE_NOTE = """## License and acknowledgements

Apache 2.0, like the base model ([LICENSE](LICENSE)). This is a modified version of
[higurashi-ai/Haru-4B](https://huggingface.co/higurashi-ai/Haru-4B) by higurashi: only the language model's Linear
weights were changed. The codec weights are the VibeVoice acoustic tokenizer (Copyright (c) 2025 Microsoft, MIT);
see [NOTICE](NOTICE). Calibration and evaluation used FLEURS (Conneau et al., CC BY 4.0) and LibriSpeech (CC BY 4.0)."""

NOTICE = """Haru-4B quantized checkpoint
Modified from higurashi-ai/Haru-4B (Apache License 2.0, higurashi): the language model's Linear
weights were quantized; every other tensor is unchanged.

The audio codec weights (codec.*) are the VibeVoice acoustic tokenizer:
Copyright (c) 2025 Microsoft, MIT License.

Calibration and evaluation used audio from google/fleurs (CC BY 4.0) and LibriSpeech (CC BY 4.0);
no audio is included in this repository.
"""

FRONT = """---
license: apache-2.0
base_model: higurashi-ai/Haru-4B
base_model_relation: quantized
pipeline_tag: audio-to-audio
language: [en, es, pt, de, fr, zh, ja, ru, ko]
datasets: [google/fleurs]
tags: [haru, speech, full-duplex, speech-to-speech, spoken-dialogue, compressed-tensors, {tag}, marlin, vllm-omni, llm-compressor]
---
"""

BUILDS = {
    "Haru-4B-GPTQ-SAFE-G128": dict(
        repo="afanasjev/Haru-4B-W4A16-Marlin", tag="w4a16", gate="lm-gptq-safe-g128", live="gptq-safe",
        mem="5.42 GiB", bits=4, calib=CALIB_GPTQ,
        title="Haru-4B W4A16 (GPTQ, Marlin)",
        intro="""A 4-bit weight-only (W4A16) build of [higurashi-ai/Haru-4B](https://huggingface.co/higurashi-ai/Haru-4B),
the full-duplex speech-to-speech model, for serving with vLLM-Omni. The language model's weights are INT4 (GPTQ,
calibrated on Haru's own speech-session inputs); the audio parts are untouched.

| | Base model (bf16) | This checkpoint |
|---|---|---|
| File size | 10.54 GB | 5.47 GB (5.09 GiB) |
| Weights in GPU memory (vLLM) | 10.12 GiB | 5.42 GiB |
| Time per 133 ms frame, median (DGX Spark) | 66-67 ms | 37 ms |
| Text KL vs bf16 on held-out sessions | 0.0028 (fp32 vs bf16 noise) | 0.0079 |
| Turn-taking (PAD/EOP) agreement | 99.94% (noise) | 99.78% |

For the smallest quality loss at 8 bits, see [afanasjev/Haru-4B-W8A16-Marlin](https://huggingface.co/afanasjev/Haru-4B-W8A16-Marlin).""",
        lm_state="Linear layers INT4 (2,692 M parameters), except layer 0's linear attention, layer 31 and `in_proj_b` / `in_proj_a`; embedding and norms bf16",
        quantized="""## What is quantized

| | |
|---|---|
| Method | GPTQ ([llm-compressor](https://github.com/vllm-project/llm-compressor) 0.15.0 `GPTQModifier`), `actorder="static"`, damping 0.01, block size 128, sequential pipeline in fp32 |
| Weights | INT4, symmetric, group size 128 (one scale per 128 inputs), compressed-tensors `pack-quantized` |
| Activations | bf16 (not quantized) |
| Quantized | Linear layers of `lm.layers.*`: MLP `gate_proj` / `up_proj` / `down_proj`, full attention `q_proj` / `k_proj` / `v_proj` / `o_proj`, Gated DeltaNet `in_proj_qkv` / `in_proj_z` / `out_proj`: 190 layers, 2,692 M parameters |
| Kept in bf16 | layer 0 `linear_attn.*` and all of layer 31 (see below); every `linear_attn.in_proj_b` / `in_proj_a` (32 outputs each, fused to 64 in vLLM); the tied embedding / output table; norms, `conv1d`, `A_log`, `dt_bias`; all audio parts |

**Why layers 0 and 31 stay in bf16.** A sensitivity scan with round-to-nearest 4-bit on text showed almost all of
the loss in two places: quantizing everything raised perplexity from 11.0 to 105, while keeping layer 0's linear
attention and layer 31 in bf16 brought it back to 9.8. GPTQ also reported by far its largest reconstruction errors
in layer 31. Keeping them costs 0.2 GiB. With GPTQ the gain is small but consistent: KL 0.0079 against 0.0103 for
quantizing every layer, with a lower audio-latent error too (table below).

**Why calibration matters here.** Round-to-nearest 4-bit with no data scored fine on plain text but broke the model
in use: its text stream turned to fragments (" . I . The . I The The") in every live run. GPTQ on the captured
session inputs fixes that (KL 1.02 → 0.0079).""",
        steps="""2. **Capture** the language model's inputs during 72 duplex sessions (see Calibration data).
3. **Quantize** with `GPTQModifier` on 63 captured sessions as an `inputs_embeds` dataset, model in fp32,
   `targets="Linear"`, `ignore=["lm_head", "re:.*linear_attn\\.in_proj_[ba]$", "re:^model\\.layers\\.0\\.linear_attn\\.", "re:^model\\.layers\\.31\\."]`;
   cast the unquantized tensors back to bf16.""",
    ),
    "Haru-4B-W8A16": dict(
        repo="afanasjev/Haru-4B-W8A16-Marlin", tag="w8a16", gate="lm-w8a16", live="w8a16",
        mem="6.97 GiB", bits=8, calib=CALIB_W8,
        live_note="""

The text column is from the published weights. The timings are from the first run of the same build, before
81 norm tensors were reset to the base model's exact values (an llm-compressor calibration round trip had moved
them by up to 0.016); that reset does not change the work done per frame, and the repeat runs were slowed by
another GPU job.""",
        title="Haru-4B W8A16 (Marlin)",
        intro="""An 8-bit weight-only (W8A16) build of [higurashi-ai/Haru-4B](https://huggingface.co/higurashi-ai/Haru-4B),
the full-duplex speech-to-speech model, for serving with vLLM-Omni. Of the quantized builds tried, it stays closest
to bf16; the audio parts are untouched.

| | Base model (bf16) | This checkpoint |
|---|---|---|
| File size | 10.54 GB | 7.03 GB (6.55 GiB) |
| Weights in GPU memory (vLLM) | 10.12 GiB | 6.97 GiB |
| Time per 133 ms frame, median (DGX Spark) | 66-67 ms | 42 ms |
| Text KL vs bf16 on held-out sessions | 0.0028 (fp32 vs bf16 noise) | 0.0055 |
| Turn-taking (PAD/EOP) agreement | 99.94% (noise) | 99.86% |

For the smallest and fastest build, see [afanasjev/Haru-4B-W4A16-Marlin](https://huggingface.co/afanasjev/Haru-4B-W4A16-Marlin).""",
        lm_state="Linear layers INT8 (2,810 M parameters), except `in_proj_b` / `in_proj_a`; embedding and norms bf16",
        quantized="""## What is quantized

| | |
|---|---|
| Method | Round-to-nearest ([llm-compressor](https://github.com/vllm-project/llm-compressor) 0.15.0 `QuantizationModifier`, scheme `W8A16`), no calibration data |
| Weights | INT8, symmetric, group size 128, compressed-tensors `pack-quantized` |
| Activations | bf16 (not quantized) |
| Quantized | every Linear layer of `lm.layers.*` (MLP, full attention, Gated DeltaNet `in_proj_qkv` / `in_proj_z` / `out_proj`): 200 layers, 2,810 M parameters |
| Kept in bf16 | every `linear_attn.in_proj_b` / `in_proj_a` (32 outputs each, fused to 64 in vLLM); the tied embedding / output table; norms, `conv1d`, `A_log`, `dt_bias`; all audio parts |

**Why weight-only.** An FP8 W8A8 build (FP8 weights per channel, dynamic per-token FP8 activations) was tried
first. It looked near-lossless on plain text (KL 0.011) but not on Haru's real inputs, where speech and text
embeddings are summed (KL 0.85, table below). Weight-only INT8 keeps activations in bf16 and does not have that problem.""",
        steps="""2. *(No capture needed for this build.)*
3. **Quantize** with `QuantizationModifier(targets="Linear", scheme="W8A16", ignore=["lm_head", "re:.*linear_attn\\.in_proj_[ba]$"])`
   (data-free).""",
    ),
}

for name, b in BUILDS.items():
    d = S / "work" / name
    body = "\n\n".join([
        f"# {b['title']}",
        b["intro"],
        COMMON_ARCH.format(lm_state=b["lm_state"]),
        b["quantized"],
        FILES.format(bits=b["bits"]),
        SERVE.format(repo=b["repo"]),
        b["calib"],
        METRICS.format(comparison=comparison(b["gate"]), per_language=per_language(b["gate"])),
        LIVE.format(live=live_table(b["live"], b["mem"]), live_note=b.get("live_note", "")),
        REPRO.format(steps=b["steps"]),
        LIMITS,
        LICENSE_NOTE,
    ])
    (d / "README.md").write_text(FRONT.format(tag=b["tag"]) + "\n" + body + "\n")
    (d / "LICENSE").unlink(missing_ok=True)
    shutil.copy(S / "Haru" / "LICENSE", d / "LICENSE")
    (d / "NOTICE").write_text(NOTICE)
    print("wrote", d / "README.md", len(body), "chars")
