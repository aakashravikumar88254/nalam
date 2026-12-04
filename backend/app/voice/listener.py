"""How the patient sounds - two independent ears, one code decision (safety/voice_tone.py).

1. The live model itself hears the voice and may call report_voice_concern.
2. VoiceListener, in parallel: after each patient turn, the patient's own audio from that turn (only their line, about
   2-10 s) goes to a separate Gemini audio request that rates ONLY the voice. In simulated calls the live model
   called a clearly breathless voice "calm", while a separate audio check rated the same audio breathless - so the
   tone check does not depend on the talking model noticing.
Both go through handle_signs(): code decides the level, the question to ask, the alert and the 108 sentence.

The listener is best effort: it never blocks the call, a failed or slow request is skipped (LIVE_LISTENER=0 turns
it off). Audio goes to Google, as for the live model itself. Signs below LISTENER_MIN_CONFIDENCE are ignored, and an
emergency from the listener alone needs LISTENER_EMERGENCY_CONFIDENCE.
"""

import asyncio
import io
import json
import os
import re
import time
import wave

import numpy as np
from loguru import logger

from app.agent import followup
from app.config import settings
from app.safety import voice_tone
from app.voice.session import VoiceSession

ENABLED = os.getenv("LIVE_LISTENER", "1") != "0"
MODELS = [m for m in os.getenv("LIVE_LISTENER_MODELS", "gemini-3.5-flash-lite,gemini-2.5-flash-lite").split(",") if m]
LISTENER_MIN_CONFIDENCE = 0.7
LISTENER_EMERGENCY_CONFIDENCE = 0.85
MIN_SPEECH_S = 1.2
MAX_SPEECH_S = 10.0
MIN_INTERVAL_S = 5.0

PROMPT = ("Clip of an elderly patient talking on a phone line (8 kHz, may be noisy). Judge ONLY how the voice sounds - "
          "ignore the words and the line quality. Possible signs: " + ", ".join(
              f"{k} ({v[0]})" for k, v in voice_tone.SIGNS.items()) + ". Answer with JSON only: "
          '{"signs": [...], "confidence": 0.0-1.0, "heard": "one short line"} - "signs": [] if the voice sounds normal '
          "for an elderly person.")


def instruction_for(outcome: voice_tone.VoiceOutcome) -> str:
    if outcome.level >= 3:
        from app.voice.guards import EMERGENCY_NEXT
        return "The system has just told them to call 108 and is alerting their family and doctor. " + EMERGENCY_NEXT
    if outcome.ask:
        told = " Their doctor has been informed." if outcome.level == 2 else ""
        return (f"In one short, gentle sentence say their voice sounds a little different today, then ask: "
                f"\"{outcome.ask}\" (in their language).{told} If they then describe a symptom, call log_symptom.")
    return "This is how they usually sound (earlier calls). Nothing to ask; carry on."


async def handle_signs(s: VoiceSession, gate, signs: list[str], heard: str, source: str, min_gap: int = 1,
                       allow_emergency: bool = True) -> dict:
    """One decision for both ears. Returns {"level", "decided_by_code", "instruction_for_agent"}."""
    for sign in signs:
        s.voice_heard.setdefault(sign, set()).add(s.tools.patient_turn)
    outcome = voice_tone.decide(signs, s.voice_asked, s.context.get("voice_history", []), s.tools.patient_turn,
                                min_gap, s.voice_heard)
    if outcome.level >= 3 and not allow_emergency:
        outcome = voice_tone.VoiceOutcome(2, outcome.reason + " (listener, not confident enough for an emergency)",
                                          "", outcome.signs)
    for sign in outcome.signs:
        s.voice_asked.setdefault(sign, s.tools.patient_turn)
    already_told_108 = s.tools.emergency_spoken
    if outcome.level >= 1 or source == "model":
        await followup.save_voice_note(s.tools, f"concern:{source}", outcome.signs, heard, level=outcome.level,
                                       reason=f"{outcome.reason} ({'heard by the assistant' if source == 'model' else 'voice check'})")
    if outcome.level >= 3 and not already_told_108:
        await gate.speak_fixed("emergency", interrupt=source != "model")
    logger.warning(f"LIVE VOICE ({source}): {outcome.signs} '{heard}' -> level {outcome.level} ({outcome.reason})")
    return {"level": outcome.level, "decided_by_code": outcome.reason, "instruction_for_agent": instruction_for(outcome)}


def _wav(pcm: bytes, rate: int) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm)
    return buf.getvalue()


def speech_only(pcm: bytes, rate: int) -> bytes:
    """Drop the silent 20 ms frames (the line is mostly silence between turns)."""
    n = rate // 50
    x = np.frombuffer(pcm[: len(pcm) // (2 * n) * 2 * n], dtype=np.int16).reshape(-1, n).astype(np.float32)
    if not len(x):
        return b""
    loud = np.sqrt((x ** 2).mean(axis=1)) > 300
    return x[loud].reshape(-1).astype(np.int16).tobytes()


def parse(text: str) -> dict | None:
    m = re.search(r"\{.*\}", text or "", re.DOTALL)
    try:
        return json.loads(m.group(0)) if m else None
    except json.JSONDecodeError:
        return None


class VoiceListener:
    """Collects the patient's audio; after each patient turn rates it in the background."""

    def __init__(self, s: VoiceSession, on_result):
        self._s = s
        self._on_result = on_result          # async (signs, heard, confidence) -> None
        self._buf = bytearray()
        self._rate = 8000
        self._busy = False
        self._last = 0.0
        self._client = None
        self.results: list[dict] = []

    def add_audio(self, audio: bytes, rate: int):
        if not ENABLED:
            return
        self._rate = rate
        self._buf += audio
        del self._buf[: max(0, len(self._buf) - int(rate * 2 * 15))]   # keep the last 15 s

    def turn_ended(self):
        """Called on the patient's transcript: rate the audio since the last turn."""
        if not ENABLED or self._busy or time.monotonic() - self._last < MIN_INTERVAL_S:
            return
        speech = speech_only(bytes(self._buf), self._rate)
        self._buf.clear()
        if len(speech) < MIN_SPEECH_S * self._rate * 2:
            return
        speech = speech[-int(MAX_SPEECH_S * self._rate * 2):]
        self._busy, self._last = True, time.monotonic()
        asyncio.get_running_loop().create_task(self._rate_voice(_wav(speech, self._rate)))

    async def _rate_voice(self, wav_bytes: bytes):
        try:
            from google import genai
            from google.genai import types
            self._client = self._client or genai.Client(api_key=settings.gemini_api_key)
            for model in MODELS:
                try:
                    r = await asyncio.wait_for(self._client.aio.models.generate_content(model=model, contents=[
                        types.Part.from_bytes(data=wav_bytes, mime_type="audio/wav"), PROMPT]), 8)
                except Exception as e:  # noqa: BLE001  busy / quota / slow: next model, else skip this turn
                    logger.info(f"LIVE LISTENER {model} unavailable ({type(e).__name__})")
                    continue
                data = parse(r.text) or {}
                signs = [x for x in data.get("signs") or [] if x in voice_tone.SIGNS]
                conf = float(data.get("confidence") or 0)
                self.results.append({"signs": signs, "confidence": conf, "heard": data.get("heard", "")})
                logger.info(f"LIVE LISTENER: {signs} conf {conf:.2f} '{data.get('heard', '')}'")
                if signs and conf >= LISTENER_MIN_CONFIDENCE:
                    await self._on_result(signs, str(data.get("heard", "")), conf)
                return
        finally:
            self._busy = False
