import os

os.environ["TOKENIZERS_PARALLELISM"] = "false"

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from llmcompressor import oneshot
from llmcompressor.modifiers.quantization import GPTQModifier

# Hy-MT3-7B is `hunyuan_v1_dense` and is implemented natively in transformers>=5.6.
MODEL_ID = "tencent/Hy-MT3-7B"
SAVE_DIR = "./Hy-MT3-7B-W4A16-Marlin"

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    dtype=torch.bfloat16,
    device_map="cuda",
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
    ignore=["lm_head"],
)

oneshot(
    model=model,
    dataset=ds,
    recipe=recipe,
    max_seq_length=2048,
    num_calibration_samples=256,
    output_dir=SAVE_DIR,
)

tokenizer.save_pretrained(SAVE_DIR)
print(f"Done! Quantized checkpoint saved to {SAVE_DIR}")
