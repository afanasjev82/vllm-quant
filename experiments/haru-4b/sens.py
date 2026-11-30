import sys, re, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
work = sys.argv[1]
tok = AutoTokenizer.from_pretrained(f"{work}/lm-bf16")
text = ("The history of the printing press begins in the fifteenth century, when Johannes Gutenberg combined "
        "movable metal type, oil-based ink and a wooden press adapted from wine making. Within fifty years, "
        "presses were operating in more than two hundred cities across Europe, and the price of books fell sharply. "
        "Scholars could compare identical copies of a text, which made errors easier to find and correct. ") * 2
ids = tok(text, return_tensors="pt").input_ids
base = AutoModelForCausalLM.from_pretrained(f"{work}/lm-bf16", dtype=torch.bfloat16).eval()
orig = {n: m.weight.detach().clone() for n, m in base.named_modules() if isinstance(m, torch.nn.Linear) and n.startswith("model.layers.")}

def rtn(w, group=128):
    o, i = w.shape
    g = w.float().reshape(o, i // group, group)
    scale = g.abs().amax(-1, keepdim=True).clamp(min=1e-8) / 7.5   # llm-compressor symmetric int4 range [-8, 7]
    q = (g / scale).round().clamp(-8, 7)
    return (q * scale).reshape(o, i).to(w.dtype)

def ppl(pattern):
    with torch.no_grad():
        for n, m in base.named_modules():
            if n in orig:
                skip = re.search(r"linear_attn\.in_proj_[ba]$", n)
                m.weight.copy_(rtn(orig[n]) if (not skip and re.search(pattern, n)) else orig[n])
        loss = torch.nn.functional.cross_entropy(base(ids).logits.float()[0, :-1], ids[0, 1:])
    return loss.exp().item()

for label, pat in [
    ("only layer 0", r"layers\.0\."),
    ("only l0 linear_attn", r"layers\.0\.linear_attn\."),
    ("only l0 mlp", r"layers\.0\.mlp\."),
    ("only l0 mlp.down", r"layers\.0\.mlp\.down_proj"),
    ("only l0 mlp gate+up", r"layers\.0\.mlp\.(gate|up)_proj"),
    ("only layer 31", r"layers\.31\."),
    ("all but l0 mlp", r"^(?!model\.layers\.0\.mlp\.)"),
    ("all but l0", r"layers\.([1-9]|[12][0-9]|3[01])\."),
    ("all but l0, l31", r"layers\.([1-9]|[12][0-9]|30)\."),
]:
    print(f"{label:22s} ppl {ppl(pat):8.2f}", flush=True)
