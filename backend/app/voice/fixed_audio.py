"""Fixed safety sentences, pre-recorded in the voice model's own voice (scripts/make_fixed_audio.py),
so code-decided sentences are never reworded by a model and still sound like the same assistant."""

from pathlib import Path

from app.voice import texts

AUDIO_DIR = Path(__file__).resolve().parents[2] / "models" / "fixed_audio"
SAMPLE_RATE = 24000   # Gemini audio: 16-bit mono PCM

FIXED = {"emergency": texts.EMERGENCY, "self_harm": texts.SELF_HARM, "safety_net": texts.SAFETY_NET}


def fixed_texts() -> dict[tuple[str, str], str]:
    return {(key, lang): text for key, by_lang in FIXED.items() for lang, text in by_lang.items()}


def load(key: str, language: str) -> bytes | None:
    """The recording, or None if it is missing or out of date (then the bot asks the model to say the text)."""
    pcm, txt = AUDIO_DIR / f"{key}_{language}.pcm", AUDIO_DIR / f"{key}_{language}.txt"
    if pcm.exists() and txt.exists() and txt.read_text() == FIXED[key][language]:
        return pcm.read_bytes()
    return None
