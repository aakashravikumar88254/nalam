"""Record the fixed safety sentences for the voice bot (app/voice/), once, in the SAME voice as
the voice model - so the code-decided sentences (emergency, safety-net) sound like the same assistant and are never
reworded by a model.

  PYTHONPATH=. uv run --extra s2s python scripts/make_fixed_audio.py          # only missing / changed sentences
  PYTHONPATH=. uv run --extra s2s python scripts/make_fixed_audio.py --all

Uses Gemini text-to-speech on GEMINI_API_KEY (free tier, ~9 requests). Output: backend/models/fixed_audio/ (gitignored):
<key>_<lang>.pcm (16-bit mono PCM, 24 kHz) + <key>_<lang>.txt (the text it says; a changed text is re-recorded).
"""

import argparse
import asyncio
import io
import os
import sys
import wave
from pathlib import Path

import numpy as np

from google import genai
from google.genai import types

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.config import settings  # noqa: E402
from app.voice.fixed_audio import AUDIO_DIR, SAMPLE_RATE, fixed_texts  # noqa: E402

MODEL = os.getenv("S2S_TTS_MODEL", "models/gemini-3.8-flash-tts")
VOICE = os.getenv("S2S_VOICE", "Kore")
PACE_S = 21


async def record(client: genai.Client, text: str) -> bytes:
    response = await client.aio.models.generate_content(
        model=MODEL, contents=text,
        config=types.GenerateContentConfig(
            response_modalities=["AUDIO"],
            speech_config=types.SpeechConfig(voice_config=types.VoiceConfig(
                prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name=VOICE)))))
    part = response.candidates[0].content.parts[0]
    mime, data = part.inline_data.mime_type or "", part.inline_data.data
    if "wav" in mime:
        return to_pcm(data)
    if f"rate={SAMPLE_RATE}" not in mime:
        raise RuntimeError(f"unexpected audio format {mime}")
    return data


def to_pcm(wav_bytes: bytes) -> bytes:
    """WAV -> 16-bit mono PCM at SAMPLE_RATE."""
    with wave.open(io.BytesIO(wav_bytes)) as w:
        rate, channels, width = w.getframerate(), w.getnchannels(), w.getsampwidth()
        frames = w.readframes(w.getnframes())
    if width != 2:
        raise RuntimeError(f"unexpected sample width {width}")
    x = np.frombuffer(frames, dtype=np.int16).reshape(-1, channels).mean(axis=1)
    if rate != SAMPLE_RATE:
        x = np.interp(np.linspace(0, len(x), int(len(x) * SAMPLE_RATE / rate), endpoint=False), np.arange(len(x)), x)
    return np.clip(x, -32768, 32767).astype(np.int16).tobytes()


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true", help="re-record everything")
    args = ap.parse_args()
    AUDIO_DIR.mkdir(parents=True, exist_ok=True)
    client = genai.Client(api_key=settings.gemini_api_key, http_options={"api_version": "v1beta"})
    for (key, lang), text in fixed_texts().items():
        pcm, txt = AUDIO_DIR / f"{key}_{lang}.pcm", AUDIO_DIR / f"{key}_{lang}.txt"
        if not args.all and pcm.exists() and txt.exists() and txt.read_text() == text:
            continue
        audio = await record(client, text)
        await asyncio.sleep(PACE_S)   # free tier: 3 text-to-speech requests per minute
        pcm.write_bytes(audio)
        txt.write_text(text)
        print(f"{key}_{lang}: {len(audio) / (2 * SAMPLE_RATE):.1f} s")
    print(f"done: {AUDIO_DIR}")


if __name__ == "__main__":
    asyncio.run(main())
