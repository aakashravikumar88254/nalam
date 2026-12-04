"""Nurse-style symptom assessment: WHAT to ask about a symptom, and - decided in code, not by the LLM - what happens next.
The same for every patient; what differs comes from their care plan (app/care_plans): which warning sign this is,
how serious it is for them, and which red flags to screen for.

How telephone nurses work (sources in the README):
  * explore the symptom first, open questions before closed ones, in the patient's own words (OLDCARTS: onset,
    location, duration, character, aggravating/relieving, timing, severity);
  * always screen for red flags (BE-FAST stroke signs, chest pain, breathing, fainting, plus the plan's own level-3
    signs) - any red flag means emergency care;
  * the outcome comes from the answers (protocol), not from the nurse's impression;
  * close with "safety-netting" (exactly when to call for help) and check understanding (teach-back);
  * report to the doctor as SBAR (Situation, Background, Assessment, Recommendation).

Here the LLM asks the questions (naturally, one at a time) and reports the answers with finish_symptom_check;
decide() turns them into the alert level. Only code ever tells the patient to call 108.

!!! DRAFT clinical content: the questions, red flags and outcome rules must be reviewed and approved by the clinic's
    doctor before real use. !!!
"""

from dataclasses import dataclass

from app.care_plans import RED_FLAG_LEVEL, Plan

# Kept short (a live call: a light headache got 10 questions): two open questions, then the red flags in two grouped
# yes/no questions (red_flag_groups). Only a moderate or severe symptom gets the trend question too.
FIND_OUT = (
    "what it feels like and since when, in their own words",
    "whether it is there right now, and how much it stops them doing their usual things",
)
FIND_OUT_IF_NOT_MILD = "whether it is getting worse"
_GROUP_2 = {"fainted", "stroke_signs"}   # the second grouped question: fainting / stroke signs; the rest go first


@dataclass(frozen=True)
class Checklist:
    category: str                      # the warning-sign id from the care plan, or "other"
    label: str
    find_out: tuple[str, ...]          # what a nurse would want to know (the LLM asks in its own words)
    red_flags: dict[str, str]          # key -> what to ask about (yes/no); any "yes" = emergency
    level: int = 1                     # how serious this sign is for this patient (care plan)
    usual: bool = False                # reported on many calls, never serious: how they usually are (context.usual_signs)


def checklist(plan: Plan, category: str | None, usual=()) -> Checklist:
    sign = plan.sign(category) if category else None
    flags = {w.id: w.say for w in plan.all_signs() if w.level >= RED_FLAG_LEVEL and w.id != category}
    if sign is None:
        return Checklist("other", "the symptom", FIND_OUT, flags)
    if sign.id in usual and sign.level < RED_FLAG_LEVEL:
        return Checklist(sign.id, sign.say, FIND_OUT, flags, 1, usual=True)
    return Checklist(sign.id, sign.say, FIND_OUT, flags, sign.level)


def red_flag_groups(c: Checklist) -> list[list[str]]:
    """The red flags as two questions: chest / breathing (+ the plan's own level-3 signs), then fainting / stroke."""
    first = [k for k in c.red_flags if k not in _GROUP_2]
    second = [k for k in c.red_flags if k in _GROUP_2]
    return [g for g in (first, second) if g]


@dataclass
class Outcome:
    level: int           # 1 = doctor's report, 2 = SMS doctor (+ family) now, 3 = emergency (108 + family + doctor)
    reason: str
    tell_108: bool = False        # code says "if it gets worse, call 108" (severe / getting worse only)
    notify_family: bool = False   # the family is told too (moderate and up)


def decide(c: Checklist, red_flags: list[str], how_bad: str, happening_now: bool, trend: str) -> Outcome:
    """The outcome of an assessment - in code, from the answers. It can only ever raise, never lower, an alert."""
    flags = [f for f in red_flags if f in c.red_flags]
    if flags:
        return Outcome(3, "red flag: " + "; ".join(c.red_flags[f] for f in flags), notify_family=True)
    # Severe or getting worse: doctor + family now, and the patient is told to call 108 if it gets worse.
    if how_bad == "severe":
        return Outcome(2, "severe", tell_108=True, notify_family=True)
    if trend == "worse":
        return Outcome(2, "getting worse since the last call", tell_108=True, notify_family=True)
    # Moderate: doctor + family now, no 108 advice (only for severe / worse - the patient's doctor decided, Nov 2026).
    if how_bad == "moderate" and happening_now and not c.usual:   # usual for them: only severe / worse / red flag
        return Outcome(2, "moderate and happening now", notify_family=True)
    if c.level >= 2 and happening_now:
        return Outcome(2, f"{c.label} - a warning sign in their care plan, happening now", notify_family=True)
    if c.usual:
        return Outcome(1, f"as on earlier calls (usual for them), {how_bad}" + (", ongoing" if trend == "same" else ""))
    return Outcome(1, "mild" + (", ongoing" if trend == "same" else ""))


def sbar(patient: dict, label: str, answers: dict, outcome: Outcome, readings: list[dict]) -> str:
    """The note for the doctor: Situation, Background, Assessment, Recommendation."""
    p = patient
    last = "; ".join(r["reading"] for r in readings[:3]) or "none in the last 7 days"
    flags = ", ".join(answers.get("red_flags_present") or []) or "none"
    return (f"S: {p['name']} ({p['age']}) reports {label}: {answers.get('what_it_feels_like') or '-'}. "
            f"Started: {answers.get('started') or '-'}; now: {'yes' if answers.get('happening_now') else 'no'}; "
            f"trend: {answers.get('trend', 'new')}.\n"
            f"B: {', '.join(p['conditions'])}. Recent readings: {last}.\n"
            f"A: severity {answers.get('how_bad')}; red flags: {flags}. {answers.get('notes') or ''}\n"
            f"R: level {outcome.level} ({outcome.reason}).")
