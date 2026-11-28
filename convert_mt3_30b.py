import os

os.environ["TOKENIZERS_PARALLELISM"] = "false"

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from llmcompressor import oneshot
from llmcompressor.modifiers.quantization import GPTQModifier
from llmcompressor.utils import load_context

# Hy-MT3-30B-A3B is `hy_v3` (MoE, 128 experts + 1 shared) and is implemented
# natively in transformers>=5.6. Loading inside `load_context()` linearizes the
# fused 3-D expert weights into plain `nn.Linear` modules, which is required for
# the recipe below to actually quantize the experts.
MODEL_ID = "tencent/Hy-MT3-30B-A3B"
SAVE_DIR = "./Hy-MT3-30B-A3B-W4A16-Marlin"

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)

with load_context():
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        dtype=torch.bfloat16,
        device_map=None,
        low_cpu_mem_usage=True,
        trust_remote_code=True,
    )

ds = load_dataset("HuggingFaceH4/ultrachat_200k", split="train_sft[:256]")


def preprocess(example):
    return {
        "text": tokenizer.apply_chat_template(
            example["messages"],
            tokenize=False,
        )
    }


ds = ds.map(preprocess)

recipe = GPTQModifier(
    targets="Linear",
    scheme="W4A16",
    ignore=["lm_head", "re:.*mlp\\.gate$"],
)

oneshot(
    model=model,
    dataset=ds,
    recipe=recipe,
    pipeline="sequential",
    max_seq_length=2048,
    num_calibration_samples=256,
    moe_calibrate_all_experts=True,
    output_dir=SAVE_DIR,
)

tokenizer.save_pretrained(SAVE_DIR)
print(f"Done! Quantized checkpoint saved to {SAVE_DIR}")
