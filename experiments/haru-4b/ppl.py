import sys, torch, time
from transformers import AutoModelForCausalLM, AutoTokenizer
work = sys.argv[1]
tok = AutoTokenizer.from_pretrained(f"{work}/lm-bf16")
text = ("The history of the printing press begins in the fifteenth century, when Johannes Gutenberg combined "
        "movable metal type, oil-based ink and a wooden press adapted from wine making. Within fifty years, "
        "presses were operating in more than two hundred cities across Europe, and the price of books fell sharply. "
        "Scholars could compare identical copies of a text, which made errors easier to find and correct. ") * 2
ids = tok(text, return_tensors="pt").input_ids
print("tokens", ids.shape[1])
out = {}
for name in ("lm-bf16", sys.argv[2] if len(sys.argv) > 2 else "lm-w4a16"):
    t = time.monotonic()
    m = AutoModelForCausalLM.from_pretrained(f"{work}/{name}", dtype=torch.bfloat16).eval()
    with torch.no_grad():
        logits = m(ids).logits.float()
    loss = torch.nn.functional.cross_entropy(logits[0, :-1], ids[0, 1:])
    out[name] = logits
    print(name, type(m.model.layers[0].mlp.down_proj).__name__, "ppl", round(loss.exp().item(), 3), f"{time.monotonic()-t:.0f}s")
    del m
a, b = [v[0] for v in out.values()]
kl = torch.nn.functional.kl_div(b.log_softmax(-1), a.log_softmax(-1), log_target=True, reduction="batchmean")
print("top1 agreement", (a.argmax(-1) == b.argmax(-1)).float().mean().item(), "KL(bf16||w4a16)", kl.item(),
      "cos", torch.nn.functional.cosine_similarity(a.flatten(), b.flatten(), dim=0).item())
