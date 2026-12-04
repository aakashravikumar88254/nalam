"""How the bot adapts to ONE patient over time - decided in code from what was learned on earlier calls.

Stored per patient (patients.adaptations, JSONB), learned from:
  * the call itself: the patient says they can't hear / follow -> the speak_more_slowly tool slows the voice at once
    and remembers it; "I don't have a BP machine" -> cannot_measure (that reading is not asked on later calls, until
    they report one again - or, after RECHECK_DAYS, the bot asks once whether they have one now);
  * the summary after each call (an LLM reads the transcript; code merges what it found, services/summarizer.py);
  * the doctor (PUT /api/patients/{id}/adaptations) - a setting the doctor made is never changed by a call.

What it changes, in code (not only a hint in the prompt - a live call showed the model ignoring "hard of hearing"):
  hearing   -> slower voice (pace), at most 2 sentences per reply, very short sentences
  more_time -> waits longer before deciding they have finished (end of turn) and before checking in after silence
"""

import os
from datetime import datetime, timezone

from loguru import logger

from app.db import SessionLocal
from app.models import Patient

SLOW_PACE = 0.85        # x the normal voice speed, for someone hard of hearing / who can't follow
MORE_STOP_SECS = 1.0    # + seconds of silence before deciding they have finished (needs time to answer)
MORE_IDLE_SECS = 4.0    # + seconds before "are you there?"
# Nalam Live: Gemini's end-of-turn silence for someone who speaks slowly / pauses mid-sentence (default: Google's own)
LIVE_SLOW_SILENCE_MS = int(os.getenv("LIVE_SLOW_SILENCE_MS", "1800"))


def defaults() -> dict:
    return {"pace": float(os.getenv("SARVAM_TTS_PACE", "1.0")),
            "stop_secs": float(os.getenv("SMART_TURN_STOP_SECS", "2.0")),
            "idle_secs": float(os.getenv("USER_IDLE_SECS", "8")), "max_sentences": 3}
RECHECK_DAYS = 14                                     # then ask once whether they can measure it now
FLAGS = ("hearing", "more_time")


def settings_for(adaptations: dict | None) -> dict:
    """The voice / turn-taking / reply settings for this patient."""
    a = adaptations or {}
    out = defaults()
    if a.get("hearing"):
        out["pace"] = round(out["pace"] * SLOW_PACE, 2)
        out["max_sentences"] = 2
    if a.get("more_time"):
        out["stop_secs"] += MORE_STOP_SECS
        out["idle_secs"] += MORE_IDLE_SECS
    return out


def style_note(adaptations: dict | None) -> str:
    a = adaptations or {}
    parts = []
    if a.get("hearing"):
        parts.append("They find it hard to hear or follow: use very short, simple sentences (5-8 words), one thing at a "
                     "time; if they don't catch something, say it again with simpler words, not the same sentence.")
    if a.get("more_time"):
        parts.append("They need time to answer: don't hurry them, and don't ask again too soon.")
    return " ".join(parts)


def cannot_measure(adaptations: dict | None) -> dict[str, str]:
    """reading kind -> ISO date since when they said they can't measure it."""
    return dict((adaptations or {}).get("cannot_measure") or {})


def recheck_due(since_iso: str, now: datetime | None = None) -> bool:
    try:
        since = datetime.fromisoformat(since_iso)
    except (TypeError, ValueError):
        return True
    return ((now or datetime.now(timezone.utc)) - since).days >= RECHECK_DAYS


async def update(patient_id, changes: dict, source: str = "call") -> dict:
    """Merge changes into the patient's adaptations. A value the doctor set is never overwritten by a call."""
    async with SessionLocal() as s:
        p = await s.get(Patient, patient_id)
        if p is None:
            return {}
        a = dict(p.adaptations or {})
        by_doctor = set(a.get("set_by_doctor") or [])
        for key, value in changes.items():
            if source != "doctor" and key in by_doctor:
                continue
            if key == "cannot_measure":
                cm = dict(a.get("cannot_measure") or {})
                for kind, since in value.items():
                    if since is None:
                        cm.pop(kind, None)
                    else:
                        cm[kind] = since   # said again: the next "do you have one now?" is RECHECK_DAYS from today
                a["cannot_measure"] = cm
            else:
                a[key] = value
            if source == "doctor":
                by_doctor.add(key)
        a["set_by_doctor"] = sorted(by_doctor)
        a["updated_at"] = datetime.now(timezone.utc).isoformat()
        p.adaptations = a
        await s.commit()
    from app.services.context import invalidate_context
    await invalidate_context(patient_id)
    logger.info(f"Adaptations for patient {str(patient_id)[:8]} ({source}): {changes}")
    return a


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()
