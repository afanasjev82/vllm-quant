---
base_model: ${model.id}
base_model_relation: quantized
license: ${model.license}
pipeline_tag: translation
library_name: transformers
quantized_by: ${card.author}
tags:
${card.tags}
---

# ${output.name}

This is a calibrated **NVFP4 (`W4A4` — E2M1 weights & activations with E4M3 micro-block scales)** quantized checkpoint of [${model.id}](https://huggingface.co/${model.id}), the flagship MoE member of the third-generation Tencent Hy translation family (30B total / ~3B active parameters, 102 languages). It is built with [llm-compressor](https://github.com/vllm-project/llm-compressor) in the `compressed-tensors` format for NVIDIA Blackwell GPUs (DGX Spark GB10, RTX 5090, B200).

## Quantization Details
* **Base Model:** `${model.id}` (${model.size}, `${model.architecture}` architecture)
* **Method:** NVFP4 (`W4A4`, group size 16, FP8 micro-block scales) via `llmcompressor`, calibrated with sequential layer-by-layer onloading; activation scales are calibrated, so the checkpoint is not data-free
* **Ignored Layers:** ${quant.ignore} kept in original precision — the MoE router gates are excluded to preserve routing stability
* **Calibration Dataset:** ${calibration.num_samples} multilingual sentence pairs, each a translation prompt plus its reference translation (${calibration.source}, `max_seq_length=${calibration.max_seq_length}`, packed), with every expert routed during calibration (`moe_calibrate_all_experts`)
* **Runtime requirement:** `transformers>=5.6.0` for native `hy_v3` support

Calibration uses parallel sentences rendered as complete exchanges in the model's own chat format (the translation instruction followed by the reference translation as the assistant turn) across Germanic, Romance, Slavic and Turkic languages, CJK, Arabic, Devanagari, Thai and Vietnamese, so the quantized statistics cover both reading a request and writing the translation, in the scripts this model is actually used on.

## Deployment with vLLM (DGX Spark / GB10)

```bash
export CUTE_DSL_ARCH=sm_121a

vllm serve ${card.repo} \
  --tensor-parallel-size=1 \
  --host=0.0.0.0 \
  --port=8000 \
  --dtype=bfloat16 \
  --max-model-len=32768 \
  --served-model-name=${model.family}-30b-a3b \
  --gpu-memory-utilization=0.50 \
  -O2 \
  --max-num-seqs=32 \
  --max-num-batched-tokens=16384 \
  --enable-chunked-prefill \
  --safetensors-load-strategy=prefetch \
  --enable-prefix-caching \
  --async-scheduling \
  --quantization=compressed-tensors \
  --kv-cache-dtype=fp8 \
  --trust-remote-code
```

## Reproduce

Built with [vllm-quant](${project.url}), a recipe-driven llm-compressor wrapper (this checkpoint's recipe is `catalog/${recipe.slug}/recipe.toml` there). With Docker and the NVIDIA container toolkit:

```bash
git clone ${project.url} && cd vllm-quant
./vq ${convert.args}
```

Without Docker: `uv sync --locked`, then `uv run vllm-quant ...` with the same arguments.

## License
Inherits the **${model.license}** license from [${model.id}](https://huggingface.co/${model.id}).
