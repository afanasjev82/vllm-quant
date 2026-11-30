"""THROWAWAY spike: record the language model's real inputs during duplex sessions.

    python capture.py <haru snapshot dir> <fleurs dir> <out dir> <sessions per language> <frames> [lang ...]

Each session: the language's character card, a FLEURS clip as the model's voice, and a
user stream of other FLEURS clips of that language separated by 3-6 s of silence. The
bf16 PyTorch HaruModel runs the session frame by frame (the model's own text and audio
are fed back, as in real use) and every ``inputs_embeds`` it receives is recorded.
Output: one <lang>-<i>.pt per session with {"embeds": [T, H] bf16, "prompt_length", meta}.
"""

from __future__ import annotations

import csv
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly

from haru.models import HaruModel
from haru.prompt import card_templates, render_card
from haru.session import DuplexConfig, DuplexSession

snapshot, fleurs, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
per_lang, frames = int(sys.argv[4]), int(sys.argv[5])
langs = sys.argv[6:] or ["en_us", "es_419", "pt_br", "de_de", "fr_fr", "cmn_hans_cn", "ja_jp", "ru_ru", "ko_kr"]
CARD_LANG = {"en_us": "en", "es_419": "es", "pt_br": "pt", "de_de": "de", "fr_fr": "fr", "cmn_hans_cn": "zh",
             "ja_jp": "ja", "ru_ru": "ru", "ko_kr": "ko"}
SR, FRAME = 24000, 3200
out.mkdir(parents=True, exist_ok=True)

model = HaruModel.from_pretrained(str(snapshot))
recorded: list[torch.Tensor] = []
_forward = model.forward


def recording_forward(embeddings, cache):
    recorded.append(embeddings[0].detach().to("cpu"))
    return _forward(embeddings, cache)


model.forward = recording_forward
templates = card_templates()["templates"]
cards_dir = Path(__import__("haru").__path__[0]) / "assets" / "cards"


def load(path: Path) -> np.ndarray:
    audio, sr = sf.read(path, dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(1)
    return resample_poly(audio, SR, sr).astype(np.float32)


for lang in langs:
    rows = [r for r in csv.reader(open(fleurs / "data" / lang / "dev.tsv"), delimiter="\t", quoting=csv.QUOTE_NONE)]
    wavs = fleurs / "wav" / lang
    files = sorted({r[1] for r in rows if (wavs / r[1]).exists()})
    code = CARD_LANG[lang]
    card = render_card(json.load(open(cards_dir / f"{code}.json"))["chat"], templates[code])
    for i in range(per_lang):
        target = out / f"{lang}-{i}.pt"
        if target.exists():
            continue
        rng = random.Random(f"{lang}-{i}")
        pool = files[:]
        rng.shuffle(pool)
        reference = np.zeros(0, np.float32)
        while len(reference) < 8 * SR:  # one or more clips of one recording session, >= 8 s
            reference = np.concatenate([reference, load(wavs / pool.pop())])
        user, used = [np.zeros(SR, np.float32)], []
        while sum(map(len, user)) < frames * FRAME:
            name = pool.pop()
            used.append(name)
            user += [load(wavs / name), np.zeros(int(rng.uniform(3, 6) * SR), np.float32)]
        user = np.concatenate(user)[: frames * FRAME]

        recorded.clear()
        session = DuplexSession(model, system_prompt=card, reference=reference,
                                config=DuplexConfig(codec_backend="triton", seed=rng.randrange(2**31)))
        started = time.perf_counter()
        first = session.start()
        prompt_length = session.prompt_length
        text = [first.text]
        for k in range(frames):
            text.append(session.step(user[k * FRAME : (k + 1) * FRAME]).text)
        seconds = time.perf_counter() - started
        embeds = torch.cat(recorded, 0)
        torch.save({"embeds": embeds, "prompt_length": prompt_length, "lang": lang, "reference_seconds": len(reference) / SR,
                    "user_clips": used, "text": "".join(text), "seed_key": f"{lang}-{i}"}, target)
        print(f"{target.name}: {embeds.shape[0]} positions (prompt {prompt_length}), {seconds:.0f}s "
              f"({1000 * seconds / frames:.0f} ms/frame), text {''.join(text)[:120]!r}", flush=True)
print("CAPTURE_DONE", flush=True)
