"""The check-in's nurse logic, decided in code: symptom checks, the doctor's care-plan questions, readings the patient
can't take, and earlier symptoms to follow up. The voice bot's tools (voice/tools.py) call these; the model only
talks."""

import re
import uuid
from datetime import datetime, timedelta

from app import care_plans
from app.agent import followup
from app.agent.tools import EMERGENCY_INSTRUCTION
from app.safety import assessment
from app.voice import adapt
from app.voice.session import IST, VoiceSession

NURSE_STYLE = (
    "Talk like an experienced, caring nurse on the phone: ask plain, open questions in everyday "
    "words, the way people really talk ('இன்னைக்கு எப்படி இருக்கீங்க?', not a form to fill in). Don't explain how to "
    "answer before they have tried. Sound like talking, not reading: short sentences; ask directly ('இப்போ எப்படி "
    "இருக்கு?', not '...-னு சொல்ல முடியுமா?'); don't read their answer back to them (only numbers are read back); "
    "vary how you acknowledge ('ம்ம்', 'அப்படியா', 'நல்லது') or skip it - never start every reply with the same word. "
    "If they say something hard (pain, can't do anything, worried), first react in a few kind words ('அச்சச்சோ, "
    "கஷ்டமா இருக்கும்'). Ask ONE thing at a time - never a list of several things in one question. Call medicines by "
    "what they are for and how they look, as in their record ('the small white water tablet'); never guess what a "
    "tablet is for. If only part is missing or unclear, ask about that part only. If they seem confused, say it again "
    "more simply, in different words - never repeat the same sentence. Never ask again about something they already "
    "answered. Be patient: give them time to remember. If they talk about something else (family, their day), listen "
    "and answer warmly in one short sentence, then gently come back to your question."
)

# ---------- symptom checks ----------

MAX_OTHER_CHECKS = 2   # generic checks (complaints outside the care plan) per call


def can_start_symptom_check(s: VoiceSession, category: str) -> bool:
    """Only after identity, never during an emergency, and once per symptom per call."""
    return s.tools.verified and not s.tools.emergency and category not in s.checked_categories


def start_symptom_check(s: VoiceSession, category: str, patient_said: str, trend: str = "new",
                        symptom_id: str | None = None) -> assessment.Checklist:
    """Remember which symptom is being checked."""
    s.checked_categories.add(category)
    s.symptom_check = {"category": category, "trend": trend, "symptom_id": symptom_id, "patient_said": patient_said,
                       "nudges": 0}
    return assessment.checklist(care_plans.plan_of(s.context), category, s.context.get("usual_signs") or ())


def _group_question(c: assessment.Checklist, group: list[str]) -> str:
    return " or ".join(c.red_flags[k] for k in group)


def _ids(c: assessment.Checklist, group: list[str]) -> str:
    return "; ".join(f"{k} = {c.red_flags[k]}" for k in group)


def symptom_task(c: assessment.Checklist, patient_said: str, earlier: str = "") -> str:
    """Short: a live call asked 10 questions about a light headache. Two open questions, the trend only if it is not
    mild, then the FIRST group of warning signs - code hands out the next group when finish_symptom_check is called
    (a browser call: given every group at once, the model asked one, claimed it had asked both and finished)."""
    groups = assessment.red_flag_groups(c)
    signs = (f'Then the warning signs, as ONE short yes/no question in their language: "{_group_question(c, groups[0])}?" '
             f"(ids: {_ids(c, groups[0])}). " if groups else "")
    return (f'The patient just said: "{patient_said}". {earlier}'
            f"Check {c.label if c.label.startswith('the ') else 'the ' + c.label} like a caring nurse, briefly: one "
            "short, simple question per reply, in everyday words. Find out: " + "; ".join(c.find_out)
            + f". Only if it is NOT mild, also ask {assessment.FIND_OUT_IF_NOT_MILD}. {signs}If they already answered "
            "something, don't ask it again. Don't reassure that it is nothing, give no advice, and don't explain the "
            "cause. After their answer call finish_symptom_check (red_flags_present = the ids they said yes to): the "
            "system gives you any further warning-sign question, one at a time.")


async def complete_symptom_check(s: VoiceSession, args: dict, speak) -> tuple[dict, int | None]:
    """finish_symptom_check: code hands out the warning-sign groups one at a time and counts only the ones it handed
    out as asked, saves the assessment, decides the level, and has `speak(key)` say the fixed sentence ("emergency" /
    "safety_net"). Returns (result, level); level None = not finished yet (the next warning-sign question)."""
    check = s.symptom_check
    c = assessment.checklist(care_plans.plan_of(s.context), check.get("category"), s.context.get("usual_signs") or ())
    groups = assessment.red_flag_groups(c)
    given = check.setdefault("groups_given", 1 if groups else 0)
    handed_out = [k for g in groups[:given] for k in g]
    present = sorted(set(check.get("present") or []) | {k for k in (args.get("red_flags_present") or [])
                                                       if k in handed_out})
    check["present"] = present
    if not present and given < len(groups):   # the next warning-sign question, one at a time
        check["groups_given"] = given + 1
        nxt = groups[given]
        return {"done": False, "instruction_for_agent": (
            f'Not finished: now ask ONLY this warning-sign question, as ONE short yes/no question in their language, '
            f'and wait for the answer: "{_group_question(c, nxt)}?" (ids: {_ids(c, nxt)}). Say nothing else in this '
            "turn. Then call finish_symptom_check again.")}, None
    missing = [k for k in c.red_flags if k not in handed_out]
    kept = check.setdefault("answers", {})   # what the model reported on each call (it may say how bad only once)
    kept.update({k: v for k, v in args.items() if v not in (None, "") and k in
                 ("what_it_feels_like", "started", "happening_now", "how_bad", "notes", "trend")})
    answers = {k: kept.get(k) for k in ("what_it_feels_like", "started", "happening_now", "how_bad", "notes")}
    answers |= {"trend": kept.get("trend") or check.get("trend", "new"), "red_flags_present": present,
                "red_flags_not_asked": missing}
    result = await followup.save_assessment(s.tools, check["category"], answers,
                                            uuid.UUID(check["symptom_id"]) if check.get("symptom_id") else None)
    if result["level"] >= 3:
        s.tools.emergency_spoken = True
        await speak("emergency")
        return {"level": 3, "instruction_for_agent": EMERGENCY_INSTRUCTION}, 3
    if result.get("tell_108"):   # severe or getting worse only - not for every symptom
        s.tools.safety_net_given = True
        await speak("safety_net")
    return {"level": result["level"], "doctor_informed_now": result["level"] >= 2,
            "family_informed_now": bool(result.get("family_told")), "told_when_to_call_108": bool(result.get("tell_108"))
            }, result["level"]


def symptom_to_check(s: VoiceSession, result: dict) -> str | None:
    """The symptom category to check for a log_symptom result, or None."""
    if not result.get("saved") or result.get("alert_level", 0) >= 3:
        return None   # level 3 = emergency, handled by the emergency path
    # a care-plan sign is checked once per call; any other symptom gets its own generic check - but the same complaint
    # only once, and at most MAX_OTHER_CHECKS per call (a live call: "2 pillows" was saved as a symptom twice and the
    # patient was asked about the pillows like a pain, twice)
    category = result.get("danger_category") or f"other:{result.get('symptom_id')}"
    said_key = " ".join(str(result.get("description", "")).lower().split())
    others = sum(1 for c in s.checked_categories if c.startswith("other:"))
    if said_key in s.checked_said or (category.startswith("other:") and others >= MAX_OTHER_CHECKS):
        return None
    if not can_start_symptom_check(s, category):
        return None
    s.checked_said.add(said_key)
    return category


# ---------- earlier symptoms ----------

_DAY_WORDS = {   # what to say for when the patient mentioned it: (earlier today, yesterday, on a date)
    "ta": ("இன்னைக்கு முன்னாடி", "நேத்து", "{d}-ஆம் தேதி"),
    "hi": ("आज पहले", "कल", "{d} तारीख को"),
    "te": ("ఈరోజు ఇంతకుముందు", "నిన్న", "{d}వ తేదీన"),
    "en": ("earlier today", "yesterday", "on {d} {m}"),
}


def say_the_day(reported_at: str, language: str = "en") -> str:
    """'28 Nov 2026, 01:20 PM' -> the day word in the patient's language, worked out in CODE (live call: the model
    said 'நேத்து' - yesterday - for something said that morning)."""
    try:
        day = datetime.strptime(reported_at, "%d %b %Y, %I:%M %p").date()
    except ValueError:
        return reported_at
    today_word, yesterday_word, date_word = _DAY_WORDS.get(language, _DAY_WORDS["en"])
    today = datetime.now(IST).date()
    if day == today:
        return today_word
    if day == today - timedelta(days=1):
        return yesterday_word
    return date_word.format(d=day.day, m=day.strftime("%b"))


def symptom_groups(s: VoiceSession) -> list[list[dict]]:
    """Open symptoms from earlier calls, one group per complaint, so each is asked about once."""
    groups: dict[str, list[dict]] = {}
    for sym in s.context.get("open_symptoms", []):
        if sym["id"] in s.followed_up:
            continue
        # same warning sign, or the same words ("headache" on 28 Nov and on 3 Dec) = the same complaint
        # (browser call: the headache was asked about once per day it was mentioned)
        key = sym.get("category") or " ".join(re.sub(r"[^\w\s]", " ", sym["symptom"].lower()).split())
        groups.setdefault(key, []).append(sym)
    return list(groups.values())


def category_of(s: VoiceSession, symptom_id: str) -> str:
    return next((x.get("category") for x in s.context.get("open_symptoms", []) if x["id"] == symptom_id), None) or "other"


# ---------- the doctor's care-plan questions and readings ----------

async def record_answer(s: VoiceSession, args: dict) -> tuple[dict, str | None]:
    """The answer to one of the doctor's questions. Returns (result, warning-sign id to check now or None): a worrying
    answer that matches a warning sign in their plan is checked like a nurse."""
    plan = care_plans.plan_of(s.context)
    q = plan.question(str(args.get("id", "")))
    if q is None:
        return {"saved": False, "error": f"unknown id; use one of: {', '.join(x.id for x in plan.questions)}"}, None
    concern = bool(args.get("concern")) and bool(q.concern_if)
    sign = plan.sign(q.sign) if (concern and q.sign) else None
    s.answered_questions.add(q.id)
    await followup.save_care_answer(s.tools, q, str(args.get("answer", "")).strip(), concern,
                                    level=sign.level if sign else 1)
    return {"saved": True}, (sign.id if sign and can_start_symptom_check(s, sign.id) else None)


def reading_heard(s: VoiceSession, verdict: dict | None) -> None:
    """The judge heard the patient say a reading: kept until log_reading saves it (missed_readings)."""
    if not s.tools.verified:
        return
    for r in (verdict or {}).get("readings") or []:
        if s.readings_saved.get(r["kind"]) != r["values"]:   # saying a saved number again is not a new reading
            s.readings_heard[r["kind"]] = {"values": r["values"], "turn": s.tools.patient_turn}


def missed_readings(s: VoiceSession) -> list[str]:
    """Readings the patient said that the model never saved: they have spoken twice since (the number, then the yes to
    the read-back) with no log_reading call. The model can answer a number without calling the tool, and nothing else
    would notice the reading was lost. One note per reading."""
    if s.symptom_check or s.tools.emergency:
        return []
    late = [k for k, h in s.readings_heard.items() if s.tools.patient_turn - h["turn"] >= 2]
    return [f"The patient told you their {k} reading earlier "
            f"({'/'.join(str(v) for v in s.readings_heard.pop(k)['values'].values())}) and it is NOT saved. Save it "
            "now with log_reading - the system tells you if it needs reading back first." for k in late]


async def cannot_measure(s: VoiceSession, kind: str) -> dict:
    """'I don't have a BP machine': not asked on later calls (asked again once after adapt.RECHECK_DAYS)."""
    kind = kind.strip().lower()
    if care_plans.plan_of(s.context).reading(kind) is None:
        return {"saved": False, "error": "unknown reading kind"}
    if s.tools.verified:
        s.context["adaptations"] = await adapt.update(s.patient_id, {"cannot_measure": {kind: adapt.now_iso()}})
    s.tools.events.append({"adapt": "cannot_measure", "kind": kind})
    return {"saved": True, "instruction_for_agent": "That's fine - say kindly they can tell you if they get one. "
            "Don't ask for this reading again in this call."}
