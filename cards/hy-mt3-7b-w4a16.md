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

This is a **W4A16 (4-bit integer weights, 16-bit activations)** GPTQ quantized checkpoint of [${model.id}](https://huggingface.co/${model.id}), the third-generation Tencent Hy multilingual translation model (102 languages). It is stored in the `compressed-tensors` format for fast **Marlin** kernel execution on NVIDIA GPUs (RTX 3090 / 4090).

## Quantization Details
* **Base Model:** `${model.id}` (${model.size} parameters, `${model.architecture}` architecture)
* **Method:** GPTQ (`W4A16`, group size 128) via `llmcompressor`
* **Ignored Layers:** ${quant.ignore} kept in original precision
* **Calibration Dataset:** ${calibration.num_samples} samples from `${calibration.dataset}` (`max_seq_length=${calibration.max_seq_length}`)
* **Runtime requirement:** `transformers>=5.6.0` for native `hunyuan_v1_dense` support

## Deployment with vLLM (RTX 3090 / 4090 — 24 GB VRAM)

```bash
vllm serve ${card.repo} \
  --tensor-parallel-size=1 \
  --host=0.0.0.0 \
  --port=8000 \
  --dtype=half \
  --max-model-len=32768 \
  --served-model-name=${model.family}-7b \
  --gpu-memory-utilization=0.95 \
  -O2 \
  --max-num-seqs=64 \
  --max-num-batched-tokens=16384 \
  --enable-chunked-prefill \
  --safetensors-load-strategy=prefetch \
  --enable-prefix-caching \
  --async-scheduling \
  --kv-cache-dtype=int8_per_token_head \
  --trust-remote-code
```

## Reproduce

```bash
${command}
```

## License
Inherits the **${model.license}** license from [${model.id}](https://huggingface.co/${model.id}).
