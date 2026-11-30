"""THROWAWAY spike: teacher-forced gate for a quantized Haru language model.

    python gate.py <haru snapshot dir> <work dir> <capture dir> <held-out index> <candidate lm dir> [...]

Replays the recorded inputs of held-out sessions (one per language) through the bf16
language model and each candidate, and compares, over the session frames only:
  top1     text token agreement (argmax of the tied-embedding logits)
  stream   agreement of the frame's kind: PAD (listen), EOP (start speaking) or a text token
  eop_pad  agreement of the fp32 EOP-vs-PAD decision (the turn-taking margin)
  kl       KL(bf16 || candidate) of the text distribution, mean per frame
  latent   relative L2 error of the MeanFlow head's audio latent (same head, same noise)
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import torch

HARU_DIR = Path(os.environ.get("HARU_DIR", Path(__file__).resolve().parents[2] / "models" / "haru-4b"))
sys.path.insert(0, str(HARU_DIR / "Haru" / "haru"))
from haru.config import HaruConfig  # noqa: E402
from haru.models.meanflow_head import MeanFlowHead  # noqa: E402
from safetensors import safe_open  # noqa: E402
from transformers import AutoModelForCausalLM  # noqa: E402

snapshot, work, capture = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
held_out, candidates = int(sys.argv[4]), sys.argv[5:]
device = "cuda" if torch.cuda.is_available() else "cpu"

config = HaruConfig.from_file(snapshot / "config.json")
PAD, EOP = config.pad_token_id, config.eop_token_id
head = MeanFlowHead(config.head)
with safe_open(str(snapshot / "model.safetensors"), "pt") as f:
    head.load_state_dict({k[5:]: f.get_tensor(k) for k in f.keys() if k.startswith("head.")})
head = head.to(device=device, dtype=torch.bfloat16).eval()

sessions = sorted(capture.glob(f"*-{held_out}.pt"))
data = [torch.load(p) for p in sessions]
print("held-out sessions:", [p.stem for p in sessions], flush=True)


@torch.no_grad()
def run(lm_dir: str):
    dtype = torch.float32 if lm_dir.startswith("fp32:") else torch.bfloat16
    lm_dir = lm_dir.removeprefix("fp32:")
    kwargs = {}
    if "quantization_config" in json.loads((work / lm_dir / "config.json").read_text()):
        from transformers import CompressedTensorsConfig

        kwargs["quantization_config"] = CompressedTensorsConfig(run_compressed=False)  # dequantized weights
    model = AutoModelForCausalLM.from_pretrained(work / lm_dir, dtype=dtype, device_map=device, **kwargs).eval()
    table = model.model.embed_tokens.weight
    out = []
    for item in data:
        x = item["embeds"].to(device=device, dtype=dtype)[None]
        hidden = model.model(inputs_embeds=x).last_hidden_state[0]
        frames = hidden[item["prompt_length"] - 1 :]  # the positions that emit a frame
        out.append(frames.to(torch.bfloat16))
    del model
    return out, table


def kind(tokens):
    k = torch.full_like(tokens, 2)
    k[tokens == PAD] = 0
    k[tokens == EOP] = 1
    return k


@torch.no_grad()
def compare(ref_h, cand_h, table):
    stats = {"top1": [], "stream": [], "eop_pad": [], "kl": [], "latent": [], "spoken_ref": [], "spoken_cand": []}
    gen = torch.Generator(device=device)
    for a, b in zip(ref_h, cand_h):
        la, lb = (a @ table.T).float(), (b @ table.T).float()
        ta, tb = la.argmax(-1), lb.argmax(-1)
        stats["top1"].append((ta == tb).float().mean().item())
        stats["stream"].append((kind(ta) == kind(tb)).float().mean().item())
        ids = torch.tensor([PAD, EOP], device=device)
        ma = a.float() @ table[ids].float().T
        mb = b.float() @ table[ids].float().T
        stats["eop_pad"].append(((ma[:, 1] > ma[:, 0]) == (mb[:, 1] > mb[:, 0])).float().mean().item())
        stats["kl"].append(torch.nn.functional.kl_div(lb.log_softmax(-1), la.log_softmax(-1), log_target=True,
                                                      reduction="batchmean").item())
        stats["spoken_ref"].append((kind(ta) == 2).float().mean().item())
        stats["spoken_cand"].append((kind(tb) == 2).float().mean().item())
        gen.manual_seed(0)
        noise = torch.randn(a.shape[0], config.latent_dim, device=device, dtype=torch.bfloat16, generator=gen)
        za = head.sample(a, noise, 1.5).float()
        zb = head.sample(b, noise, 1.5).float()
        stats["latent"].append(((za - zb).norm() / za.norm()).item())
    return {k: sum(v) / len(v) for k, v in stats.items()}, {k: v for k, v in stats.items()}


ref, table = run("lm-bf16")
results = {}
for cand in candidates:
    cand_h, _ = run(cand)
    mean, per = compare(ref, cand_h, table)
    results[cand] = {"mean": mean, "per_session": {p.stem: {k: round(v[i], 4) for k, v in per.items()} for i, p in enumerate(sessions)}}
    print(f"{cand:28s} " + "  ".join(f"{k} {v:.4f}" for k, v in mean.items()), flush=True)
(work / "gate-results.json").write_text(json.dumps(results, indent=2))
