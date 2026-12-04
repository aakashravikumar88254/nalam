"""The clinic health guide (search by meaning, answers that depend on the patient's conditions, the doctor's notes
first) and readings saved through the shared tools. No LLM or speech credits used."""


import pytest

from app.agent.tools import run_tool
from app.knowledge import embedder
from app.knowledge.health_guide import retrieve, search


async def test_repeated_reading_replaces_the_first_automatically(voice_session):
    ctx = voice_session.tools
    ctx.verified = True
    await run_tool("log_reading", {"kind": "bp", "value": 120, "value2": 100}, ctx)
    r = await run_tool("log_reading", {"kind": "bp", "value": 120, "value2": 80}, ctx)  # no corrects_previous
    assert r["replaced_wrong_reading"] == "120/100"
    morning = await run_tool("log_reading", {"kind": "sugar", "value": 110, "context": "fasting"}, ctx)
    night = await run_tool("log_reading", {"kind": "sugar", "value": 150, "context": "post_meal"}, ctx)
    assert "replaced_wrong_reading" not in morning and "replaced_wrong_reading" not in night  # different readings


def test_health_guide_retrieval():
    conds, drugs = ["Type 2 diabetes", "Hypertension"], ["Metformin", "Amlodipine"]
    top = lambda q, c=conds, d=drugs: [e.id for e, _ in search(q, c, d)][:1]  # noqa: E731
    assert top("Can I drink tea after my tablet?") == ["tea_coffee"]
    assert top("Can I eat mango?") == ["fruits"]
    assert top("Is pickle okay?") == ["salt"]
    assert top("Is grapefruit okay?", d=["Metformin"]) == []      # drug-specific entry only with Amlodipine
    assert top("Can I eat pizza?") == []                            # not in the guide -> doctor ticket
    assert top("Can I stop Metformin?") == []                       # never answers medicine changes


async def test_health_guide_tool(voice_session):
    voice_session.tools.verified = True
    r = await run_tool("search_health_guide", {"question": "Can I drink coffee after the morning tablet?"}, voice_session.tools)
    assert r["found"] and "water" in r["candidates"][0]["answer"]
    assert "create_doctor_ticket" in r["instruction_for_agent"]       # the LLM sends it to the doctor if none fits
    voice_session.tools.med_change_asked = True                        # the judge heard "can I stop it?"
    r = await run_tool("search_health_guide", {"question": "Can I stop my Metformin?"}, voice_session.tools)
    assert not r["found"]                                              # medicine changes never get a guide answer


@pytest.mark.skipif(not embedder.available(), reason="search model not downloaded (backend/models/embed)")
def test_health_guide_search_by_meaning():
    """Live call: 'Can the patient drink tea?' and Tamil questions found nothing with keyword search."""
    conds, drugs = ["Type 2 diabetes", "Hypertension"], ["Metformin", "Amlodipine"]
    top3 = lambda q, words="": [e.id for e, _ in retrieve(q, words, conds, drugs)]  # noqa: E731
    assert top3("Can the patient drink tea?")[0] == "tea_coffee"
    assert "tea_coffee" in top3("", "Tea குடிக்கலாமா?")
    assert "sweetener" in top3("How much sugar can be added to tea?", "எவ்ளோ tea-ல எவ்ளோ sugar போடலாம்?")
    assert "breakfast" in top3("Can I eat chapati?", "சப்பாத்தி சாப்பிடலாமா?")
    assert "tea_coffee" in top3("Can I drink coffee?", "kaapi kudikkalaama")
    assert "fruits" in top3("Can I eat mango?", "மாம்பழம் சாப்பிடலாமா?")
    assert "tea_coffee" in top3("", "मैं चाय पी सकती हूँ?")
    assert "grapefruit" not in [e.id for e, _ in retrieve("Is grapefruit okay?", "", conds, ["Metformin"])]  # Amlodipine only


async def test_no_problems_is_not_a_symptom(voice_session):
    voice_session.tools.verified = True
    r = await run_tool("log_symptom", {"description": "No problems, no giddiness", "severity": "mild"}, voice_session.tools)
    assert not r["saved"]


def test_guide_answer_depends_on_the_patients_conditions():
    from app.knowledge.health_guide import GUIDE, answer_for
    meat = next(e for e in GUIDE if e.id == "non_veg")
    assert "small portion of mutton" in answer_for(meat, ["Migraine"])[0]                  # general
    assert "avoid mutton" in answer_for(meat, ["Heart failure"])[0]                         # heart: avoid
    assert answer_for(meat, ["Type 2 diabetes"])[1] == "diabetes"                           # diabetes: keep low
    both, why = answer_for(meat, ["Type 2 diabetes", "Hypertension"])
    assert "avoid mutton" in both and why == "hypertension"                                 # strictest wins
    water = next(e for e in GUIDE if e.id == "water")
    assert "as much as your doctor said" in answer_for(water, ["Heart failure"])[0]


def test_guide_entries_only_for_their_conditions():
    from app.knowledge.health_guide import search
    assert [e.id for e, _ in search("How do I use my inhaler?", ["COPD"])][:1] == ["inhaler_use"]
    assert search("How do I use my inhaler?", ["Type 2 diabetes"]) == []
    assert [e.id for e, _ in search("Can I eat pickle?", ["Heart failure"])][:1] == ["salt"]   # salt: BP and heart


@pytest.mark.parametrize("voice_session", [["Heart failure"]], indirect=True)
async def test_guide_tool_gives_the_heart_patient_answer(voice_session):
    voice_session.tools.verified = True
    r = await run_tool("search_health_guide", {"question": "Can I eat mutton?"}, voice_session.tools)
    meat = next(c for c in r["candidates"] if "chicken" in c["topic"])
    assert "avoid mutton" in meat["answer"] and meat["answer_is_for"] == "heart_failure"


async def test_doctors_note_comes_before_the_guide(voice_session, monkeypatch):
    # browser call: the doctor noted "he shouldn't eat dosa", but the guide's "one or two dosas" was said
    from app.db import SessionLocal
    from app.models import CareNote
    from app.services.context import invalidate_context, load_patient_context
    pid = voice_session.tools.patient_id
    async with SessionLocal() as s:
        s.add(CareNote(patient_id=pid, note="he shouldn't eat dosa", source="doctor"))
        await s.commit()
        ctx = await load_patient_context(s, pid)
    await invalidate_context(pid)
    assert ctx["doctor_notes"] == ["he shouldn't eat dosa"] and "he shouldn't eat dosa" not in ctx["care_notes"]
    voice_session.tools.verified = True
    r = await run_tool("search_health_guide", {"question": "Can I eat dosa?"}, voice_session.tools)
    assert r["found"] and r["doctor_notes_for_this_patient"] == ["he shouldn't eat dosa"]
    assert r["instruction_for_agent"].startswith("FIRST check doctor_notes")
    seen = {}   # the reply check is told the note too

    async def fake(kind, system, user):
        seen["system"] = system
        return {}
    from app.agent import judge
    monkeypatch.setattr(judge, "_ask", fake)
    await judge.check_reply("dosa is fine", "can I eat dosa?", ctx)
    assert "For this patient: he shouldn't eat dosa" in seen["system"]


@pytest.mark.parametrize("voice_session", [["Heart failure"]], indirect=True)
async def test_guide_tool_offers_the_how_to(voice_session):
    from app.agent.tools import run_tool
    voice_session.tools.verified = True
    r = await run_tool("search_health_guide", {"question": "How do I use the finger oxygen meter?"}, voice_session.tools)
    c = next(c for c in r["candidates"] if c.get("how_to_id") == "oxygen_meter")
    assert len(c["steps"]) == 4 and "ONE at a time" in r["instruction_for_agent"]
