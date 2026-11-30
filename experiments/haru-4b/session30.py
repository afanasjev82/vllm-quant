"""THROWAWAY spike: one scripted 30 s duplex session against a Haru vLLM-Omni server.

    python session30.py <base url> <voice.wav> <user.wav> <out prefix>

Sends 225 frames (30 s at 7.5 Hz) of the user clip (zero-padded), with a fixed seed,
and writes <out prefix>.wav (the model's audio) and <out prefix>.json (text + stats).
"""

from __future__ import annotations

import asyncio
import json
import sys
import time

import numpy as np

from haru.audio import load_audio, prepare_reference, save_audio
from haru.backends import FRAME_SAMPLES, SessionSettings, VllmBackend
from haru.prompt import card_templates, render_card

FRAMES = 225
url, voice_path, user_path, prefix = sys.argv[1:5]
SEED = int(sys.argv[5]) if len(sys.argv) > 5 else 1234


async def main() -> None:
    cards = json.load(open(__import__("haru").__path__[0] + "/assets/cards/en.json"))
    card = render_card(cards["chat"], card_templates()["templates"]["en"])
    voice = prepare_reference(load_audio(voice_path))
    user = load_audio(user_path)
    user = np.concatenate([user, np.zeros(FRAMES * FRAME_SAMPLES, dtype=np.float32)])[: FRAMES * FRAME_SAMPLES]

    backend = VllmBackend(url)
    await backend.load()
    conv = await backend.open(SessionSettings(system_prompt=card, reference=voice, seed=SEED))
    started = time.perf_counter()
    first = await conv.start()
    audio, text, latencies = [first.audio], [first.text], []
    for k in range(FRAMES):
        frame = await conv.step(user[k * FRAME_SAMPLES : (k + 1) * FRAME_SAMPLES])
        audio.append(frame.audio)
        text.append(frame.text)
        latencies.append(frame.seconds)
    await conv.close()
    await backend._http.close()

    out = np.concatenate(audio)
    save_audio(prefix + ".wav", out)
    rms = float(np.sqrt(np.mean(out.astype(np.float64) ** 2)))
    voiced = float(np.mean([np.sqrt(np.mean(a.astype(np.float64) ** 2)) > 0.01 for a in audio]))
    stats = {
        "frames": len(audio),
        "seconds_audio": len(out) / 24000,
        "wall_seconds": time.perf_counter() - started,
        "rms": rms,
        "voiced_frame_fraction": voiced,
        "text_frames": sum(1 for t in text if t),
        "text": "".join(text),
        "latency_ms_p50": 1000 * float(np.percentile(latencies, 50)),
        "latency_ms_p95": 1000 * float(np.percentile(latencies, 95)),
    }
    json.dump(stats, open(prefix + ".json", "w"), indent=2, ensure_ascii=False)
    print(json.dumps(stats, indent=2, ensure_ascii=False))


asyncio.run(main())
