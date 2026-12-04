"""How the patient SOUNDS - heard by the speech-to-speech model (it hears the audio itself), decided by code.

The model only reports what it hears in the voice (report_voice_concern / end_call). What happens next is decided here,
the same way for every patient, like a nurse who hears something wrong on the phone:
  * any sign -> ask one gentle, direct question about it (the patient's answer then goes through Nalam's normal checks:
    danger words, symptom check);
  * a serious sign (slurred speech, confusion, breathless) -> the doctor is told right away (level 2);
  * the SAME serious sign heard on TWO more patient turns after that question -> level 3: speech trouble / confusion /
    breathlessness that persists is a 108 sign (BE-FAST, like the red flags in safety/assessment.py). Two, not one: a
    simulated call with a normal voice went to 108 on one garbled word plus one report from the model;
  * a mild sign that was also heard on 2+ earlier calls is how this person usually sounds: recorded, no alert.
Voice alone never ends in "it's nothing": phone lines are noisy, so a sign always gets a question, never a conclusion.
Placeholder rules - to be reviewed by the clinic's doctor before any real use.
"""

from dataclasses import dataclass, field

# sign -> (what the doctor reads, serious?, the question to ask, in English; the model says it in the call's language)
SIGNS: dict[str, tuple[str, bool, str]] = {
    "slurred_speech": ("slurred or unclear speech", True,
                       "Are you finding it hard to speak, or is one side of your face, arm or leg weak or numb?"),
    "confused": ("sounded confused / not making sense", True,
                 "Are you feeling all right in your head - any dizziness, shakiness or sweating, or feeling not yourself?"),
    "breathless": ("breathless while talking", True,
                   "Are you finding it hard to breathe right now, or did you just walk or climb stairs?"),
    "very_weak_voice": ("very weak or faint voice", False, "Are you feeling very weak or tired today? Have you eaten?"),
    "very_sleepy": ("very sleepy / drowsy", False, "Are you feeling very sleepy today? Have you eaten?"),
    "in_pain": ("sounded in pain", False, "Are you in pain anywhere right now?"),
    "distressed": ("crying / very upset", False, "You sound a little upset - is everything all right? Is something worrying you?"),
    "coughing": ("coughing a lot", False, "I hear you coughing - how long have you had this cough?"),
}
SERIOUS = {k for k, (_, serious, _) in SIGNS.items() if serious}
USUAL_AFTER_CALLS = 2   # a mild sign heard on this many earlier calls is how the person usually sounds
PERSIST_TURNS = 2       # a serious sign heard on this many patient turns after asking = emergency


@dataclass
class VoiceOutcome:
    level: int                     # 0 = only recorded, 1 = in the doctor's report, 2 = doctor told now, 3 = emergency
    reason: str
    ask: str = ""                  # the one question to ask (English)
    signs: list[str] = field(default_factory=list)


def usual_signs(voice_history: list[dict]) -> set[str]:
    """Mild signs heard on at least USUAL_AFTER_CALLS earlier calls (voice_history: newest first, from the context)."""
    counts: dict[str, int] = {}
    for call in voice_history:
        for sign in set(call.get("signs") or []):
            counts[sign] = counts.get(sign, 0) + 1
    return {s for s, n in counts.items() if n >= USUAL_AFTER_CALLS and s not in SERIOUS}


def decide(signs: list[str], asked_this_call: dict[str, int], voice_history: list[dict], turn: int = 0,
           min_gap: int = 1, heard_turns: dict[str, set] | None = None) -> VoiceOutcome:
    """signs: heard now (patient turn `turn`). asked_this_call: sign -> patient turn when it was first asked about.
    heard_turns: sign -> patient turns it was heard on in this call (this one included). A serious sign counts as
    'still heard after asking' when heard on PERSIST_TURNS turns at least min_gap after asking (the model hears and asks
    in one turn: 1; the parallel listener reports a turn late: 2)."""
    signs = [s for s in dict.fromkeys(signs) if s in SIGNS]
    if not signs:
        return VoiceOutcome(0, "voice sounds as usual")
    labels = ", ".join(SIGNS[s][0] for s in signs)
    heard_turns = heard_turns or {}
    persisting = [s for s in signs if s in SERIOUS and s in asked_this_call and turn - asked_this_call[s] >= min_gap
                  and len({t for t in heard_turns.get(s, {turn}) if t - asked_this_call[s] >= min_gap}) >= PERSIST_TURNS]
    if persisting:
        return VoiceOutcome(3, f"{', '.join(SIGNS[s][0] for s in persisting)} - still heard after asking", signs=signs)
    new = sorted((s for s in signs if s not in asked_this_call), key=list(SIGNS).index)
    ask = " ".join(SIGNS[s][2] for s in new[:1])   # one question at a time, the most serious first (dict order)
    if any(s in SERIOUS for s in signs):
        return VoiceOutcome(2, f"assistant heard: {labels}", ask, signs)
    usual = usual_signs(voice_history)
    if all(s in usual for s in signs):
        return VoiceOutcome(0, f"{labels} - as on earlier calls (how they usually sound)", "", signs)
    return VoiceOutcome(1, f"assistant heard: {labels}", ask, signs)


def describe(signs: list[str]) -> str:
    return ", ".join(SIGNS[s][0] for s in signs if s in SIGNS) or "as usual"
