"""Nurse-style follow-up: a symptom is checked before moving on (outcome decided in code), earlier symptoms and doctor
replies are brought up on the next call, and only code ever says "call 108". No LLM or speech credits used."""


from sqlalchemy import select

from app.agent.guard import before_llm
from app.agent.tools import run_tool
from app.db import SessionLocal
from app.models import Ticket
from app import care_plans
from app.safety import assessment
from app.voice import checkin


# ---------- what happens after a symptom check: decided in code ----------

DIABETES = care_plans.from_conditions(["Type 2 diabetes"])
HEART = care_plans.from_conditions(["Heart failure"])


def test_outcome_is_decided_by_rules_not_the_llm():
    d = assessment.decide
    c = assessment.checklist(DIABETES, "very_thirsty")                           # a level-1 sign in the care plan
    assert d(c, ["stroke_signs"], "mild", False, "new").level == 3                # any red flag -> emergency
    assert d(c, [], "severe", False, "new").level == 2
    assert d(c, [], "mild", False, "worse").level == 2                            # worse since the last call
    assert d(c, [], "moderate", True, "new").level == 2
    assert d(assessment.checklist(DIABETES, "low_sugar_signs"), [], "mild", True, "new").level == 2  # level-2 sign, now
    assert d(c, [], "mild", False, "new").level == 1
    assert d(c, ["made_up_flag"], "mild", False, "new").level == 1               # unknown keys are ignored


def test_checklist_comes_from_the_care_plan():
    c = assessment.checklist(HEART, "leg_swelling")
    assert c.label.startswith("more swelling") and c.level == 2
    assert "breathless_at_rest" in c.red_flags and "chest_pain" in c.red_flags   # plan's level-3 signs + universal
    other = assessment.checklist(HEART, None)
    assert other.category == "other" and "stroke_signs" in other.red_flags


async def test_judge_warning_sign_starts_a_symptom_check(voice_session, judge_says):
    voice_session.tools.verified = True
    judge_says(patient={"signs": [{"id": "low_sugar_signs", "said": "கை நடுங்குது, வியர்க்குது", "negated": False}]})
    pre = await before_llm("கை நடுங்குது, ரொம்ப வியர்க்குது", voice_session.tools)
    assert pre.symptom_category == "low_sugar_signs" and not pre.emergency


async def test_judge_paraphrased_emergency(voice_session, judge_says):
    voice_session.tools.verified = True
    judge_says(patient={"signs": [{"id": "chest_pain", "said": "நெஞ்சு பாரமா இருக்கு", "negated": False}]})
    pre = await before_llm("நெஞ்சு கொஞ்சம் பாரமா இருக்குங்க", voice_session.tools)   # not in the word list
    assert pre.emergency and voice_session.tools.emergency


async def test_judge_denied_sign_is_confirmed_not_escalated(voice_session, judge_says):
    voice_session.tools.verified = True
    judge_says(patient={"signs": [{"id": "low_sugar_signs", "said": "நடுக்கம் எல்லாம் போயிடுச்சு", "negated": True}]})
    pre = await before_llm("நடுக்கம் எல்லாம் போயிடுச்சு", voice_session.tools)
    assert not pre.emergency and not pre.symptom_category and pre.urgent_notes and "do NOT have it" in pre.notes[0]


async def test_judge_medicine_change_request_makes_a_ticket(voice_session, judge_says):
    voice_session.tools.verified = True
    judge_says(patient={"med_change_request": True})
    pre = await before_llm("water tablet niruthalaama?", voice_session.tools)
    assert pre.med_change_request and voice_session.tools.med_change_asked
    async with SessionLocal() as db:
        t = await db.scalar(select(Ticket).where(Ticket.conversation_id == voice_session.conversation_id))
    assert t and t.reason == "medication_change_request"


async def test_judge_down_emergency_word_list_still_works(voice_session):
    voice_session.tools.verified = True                      # conftest: the judge is down
    pre = await before_llm("நெஞ்சு வலி இருக்கு", voice_session.tools)
    assert pre.emergency


# ---------- memory across calls, the clinic guide ----------

async def test_doctor_ticket_checks_the_clinic_guide_first(voice_session):
    s = voice_session
    s.tools.verified = True
    q = {"question": "Can I eat sweets at a function today?"}
    r = await run_tool("create_doctor_ticket", q, s.tools)
    assert not r["ticket_created"] and r["guide_answers"][0]["topic"] == "Can I eat sweets?"
    r = await run_tool("create_doctor_ticket", q | {"after_guide_check": True}, s.tools)
    assert r["ticket_created"]
    r = await run_tool("create_doctor_ticket", {"question": "When is my next appointment?"}, s.tools)
    assert r["ticket_created"]                                                     # not a guide topic: straight on


# ---------- fixes from the live call on 28 Nov ----------

def test_day_words_come_from_code(voice_session):
    from datetime import datetime, timedelta

    from app.voice.session import IST
    now = datetime.now(IST)
    fmt = lambda d: d.strftime("%d %b %Y, %I:%M %p")  # noqa: E731
    assert checkin.say_the_day(fmt(now), "ta") == "இன்னைக்கு முன்னாடி"     # not "நேத்து" for something said this morning
    assert checkin.say_the_day(fmt(now - timedelta(days=1)), "ta") == "நேத்து"
    assert checkin.say_the_day(fmt(now - timedelta(days=3)), "en").startswith("on ")


def test_same_complaint_is_asked_about_once(voice_session):
    s = voice_session
    s.context["open_symptoms"] = [
        {"id": "a", "symptom": "தலை சுத்துது.", "category": "dizzy_standing", "status": "open",
         "reported_at": "28 Nov 2026, 01:20 PM"},
        {"id": "b", "symptom": "லேசா மயக்கமா வர்ற மாதிரி இருக்கு", "category": "dizzy_standing", "status": "open",
         "reported_at": "28 Nov 2026, 01:18 PM"},
        {"id": "c", "symptom": "light stomach pain", "category": None, "status": "open", "reported_at": "28 Nov 2026, 12:44 PM"},
    ]
    groups = checkin.symptom_groups(s)
    assert sorted(len(g) for g in groups) == [1, 2]


async def test_llm_cannot_skip_the_guide_by_setting_the_flag(voice_session):
    s = voice_session
    s.tools.verified = True
    r = await run_tool("create_doctor_ticket", {"question": "Can I eat sweets at a wedding?", "after_guide_check": True},
                       s.tools)
    assert not r["ticket_created"]                       # live call: the flag was set on the first try


def test_cut_off_summary_keeps_complete_fields():
    from app.services.summarizer import _parse_json
    cut = '```json\n{\n  "summary": "Mild headache today.",\n  "care_notes": ["Has a glucometer"],\n  "risk_le'
    assert _parse_json(cut) == {"summary": "Mild headache today.", "care_notes": ["Has a glucometer"]}
