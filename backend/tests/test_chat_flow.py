"""End-to-end chat tests against the real database, with a scripted fake LLM (no API key needed).

Needs Postgres + Redis running (docker compose up -d). Creates its own throwaway patient and deletes it after.
"""

import json
import uuid

import pytest
from openai.types.chat import ChatCompletionMessage, ChatCompletionMessageToolCall
from openai.types.chat.chat_completion_message_tool_call import Function
from sqlalchemy import delete, select

from app.agent import chat
from app.agent.llm import LLM
from app.db import SessionLocal, create_tables
from app.agent import guard
from app.models import Alert, Doctor, Notification, Patient, Reading, Ticket


def _tool_call(name: str, args: dict) -> ChatCompletionMessageToolCall:
    return ChatCompletionMessageToolCall(id=f"call_{uuid.uuid4().hex[:8]}", type="function",
                                         function=Function(name=name, arguments=json.dumps(args)))


def scripted_llm(monkeypatch, script: list):
    """Each LLM.chat call returns the next scripted message: a str (final text) or a list of tool calls."""
    calls = iter(script)

    async def fake_chat(self, messages, tools=None, **kw):
        step = next(calls)
        if isinstance(step, str):
            return ChatCompletionMessage(role="assistant", content=step), "fake"
        return ChatCompletionMessage(role="assistant", content="", tool_calls=step), "fake"

    monkeypatch.setattr(LLM, "chat", fake_chat)
    monkeypatch.setattr(LLM, "__init__", lambda self, prefer="groq": None)


@pytest.fixture
async def patient():
    try:
        await create_tables()
    except Exception as e:  # pragma: no cover
        pytest.skip(f"database not available: {e}")
    phone = f"+9199{uuid.uuid4().int % 10**8:08d}"
    async with SessionLocal() as s:
        doctor = await s.scalar(select(Doctor).limit(1))
        if doctor is None:
            pytest.skip("run seed.py first")
        p = Patient(doctor_id=doctor.id, name="Test Patient", phone=phone, year_of_birth=1950, language="en", conditions=["Type 2 diabetes"])
        s.add(p)
        await s.commit()
    yield p
    async with SessionLocal() as s:
        await s.execute(delete(Notification).where(Notification.body.contains(p.name)))
        await s.delete(await s.get(Patient, p.id))
        await s.commit()


async def _start(p: Patient) -> uuid.UUID:
    conv, _, _ = await chat.start_chat(p.phone, 1950)
    return conv.id


async def test_identity_required(patient):
    with pytest.raises(chat.ChatError):
        await chat.start_chat(patient.phone, 1951)


async def test_low_sugar_reading_is_logged_and_escalated_even_if_llm_ignores_it(monkeypatch, patient):
    cid = await _start(patient)
    scripted_llm(monkeypatch, [
        [_tool_call("log_reading", {"kind": "sugar", "value": 45, "context": "fasting"})],
        "Okay, I have noted your sugar.",  # LLM 'forgets' the emergency
    ])
    r = await chat.handle_message(cid, "my sugar is 45 this morning")
    assert r.emergency
    assert "108" in r.reply  # code added the emergency instruction
    async with SessionLocal() as s:
        v = await s.scalar(select(Reading).where(Reading.patient_id == patient.id))
        a = await s.scalar(select(Alert).where(Alert.patient_id == patient.id))
    assert v.values == {"value": 45} and v.status.value == "critical_low"
    assert a.level == 3


async def test_llm_medicine_advice_is_blocked(monkeypatch, patient, judge_says):
    cid = await _start(patient)
    judge_says(patient={}, reply={"med_advice": True})
    scripted_llm(monkeypatch, ["Your sugar is fine, so you can stop the Metformin tablet."])
    r = await chat.handle_message(cid, "is my sugar okay?")
    assert r.reply == guard.SAFE_MED_REPLY["en"]
    assert {"safety": "blocked_med_advice"} in r.events


async def test_med_change_question_creates_ticket(monkeypatch, patient, judge_says):
    cid = await _start(patient)
    judge_says(patient={"med_change_request": True}, reply={})
    scripted_llm(monkeypatch, ["Please keep taking it as prescribed. I've asked your doctor."])
    await chat.handle_message(cid, "Can I stop my sugar tablet?")
    async with SessionLocal() as s:
        t = await s.scalar(select(Ticket).where(Ticket.patient_id == patient.id))
    assert t and t.reason == "medication_change_request"


async def test_tools_blocked_for_unknown_drug(monkeypatch, patient):
    cid = await _start(patient)
    scripted_llm(monkeypatch, [
        [_tool_call("log_medication", {"drug": "Aspirin", "slot": "morning", "taken": True})],
        "Noted.",
    ])
    r = await chat.handle_message(cid, "I took aspirin")
    assert r.events[0]["result"]["saved"] is False
