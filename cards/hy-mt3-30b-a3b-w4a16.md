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

This is a **W4A16 (4-bit integer weights, 16-bit activations)** GPTQ quantized checkpoint of [${model.id}](https://huggingface.co/${model.id}), the flagship MoE member of the third-generation Tencent Hy translation family (30B total / ~3B active parameters, 102 languages). It is stored in the `compressed-tensors` format for fast **Marlin** kernel execution on NVIDIA GPUs, including 24 GB cards such as the RTX 3090 / 4090.

## Quantization Details
* **Base Model:** `${model.id}` (${model.size}, `${model.architecture}` architecture)
* **Method:** GPTQ (`W4A16`, group size 128) via `llmcompressor`, calibrated with sequential layer-by-layer onloading
* **Ignored Layers:** ${quant.ignore} kept in original precision — the MoE router gates are excluded to preserve routing stability
* **Calibration Dataset:** ${calibration.num_samples} samples from `${calibration.dataset}` (`max_seq_length=${calibration.max_seq_length}`), with every expert routed during calibration (`moe_calibrate_all_experts`)
* **Runtime requirement:** `transformers>=5.6.0` for native `hy_v3` support

## Deployment with vLLM (RTX 3090 — 24 GB VRAM)

```bash
vllm serve ${card.repo} \
  --tensor-parallel-size=1 \
  --host=0.0.0.0 \
  --port=8000 \
  --dtype=half \
  --max-model-len=32768 \
  --served-model-name=${model.family}-30b-a3b \
  --gpu-memory-utilization=0.97 \
  -O2 \
  --max-num-seqs=32 \
  --max-num-batched-tokens=8192 \
  --enable-chunked-prefill \
  --safetensors-load-strategy=prefetch \
  --enable-prefix-caching \
  --async-scheduling \
  --kv-cache-dtype=int8_per_token_head \
  --compilation-config='{"max_cudagraph_capture_size": 32}' \
  --trust-remote-code
```

## Reproduce

```bash
${command}
```

## License
Inherits the **${model.license}** license from [${model.id}](https://huggingface.co/${model.id}).
