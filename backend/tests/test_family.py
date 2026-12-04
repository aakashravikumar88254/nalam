"""Family page API: a family member sees only their own parent, summaries but never transcripts, and a family session
is never a doctor session (or the reverse). Needs Postgres + Redis. No LLM or speech credits."""

import uuid

import httpx
import pytest
from sqlalchemy import delete

from app.api.auth import hash_password, make_token
from app.db import SessionLocal
from app.main import app
from app.models import (AuditLog, Channel, Conversation, ConversationStatus, Doctor, FamilyContact, Message, Patient,
                        Role)

PASSWORD = "test-only-" + uuid.uuid4().hex[:8]
SECRET_WORDS = "this exact sentence must never reach the family page"


def client(token: str | None = None) -> httpx.AsyncClient:
    c = httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test")
    if token:
        c.headers["Authorization"] = f"Bearer {token}"
    return c


@pytest.fixture
async def families():
    """Two fictional patients, each with one family member; the first had a call with a transcript and a summary."""
    out = {}
    async with SessionLocal() as s:
        doctor = Doctor(name="Dr. Test F", phone=f"+9195{uuid.uuid4().int % 10**8:08d}", specialty="GP")
        s.add(doctor)
        await s.flush()
        for key in ("a", "b"):
            p = Patient(doctor_id=doctor.id, name=f"Test Parent {key.upper()}", phone=f"+9194{uuid.uuid4().int % 10**8:08d}",
                        year_of_birth=1950, language="ta", conditions=["Type 2 diabetes"])
            s.add(p)
            await s.flush()
            f = FamilyContact(patient_id=p.id, name=f"Test Child {key.upper()}", relation="son",
                              phone=f"+9193{uuid.uuid4().int % 10**8:08d}", password_hash=hash_password(PASSWORD))
            s.add(f)
            await s.flush()
            out[key] = (p, f)
        conv = Conversation(patient_id=out["a"][0].id, channel=Channel.voice_outbound, status=ConversationStatus.completed,
                            summary="Took morning tablets. Fasting sugar 128 (in range).")
        s.add(conv)
        await s.flush()
        s.add(Message(conversation_id=conv.id, role=Role.patient, text=SECRET_WORDS))
        await s.commit()
    yield out
    async with SessionLocal() as s:
        for p, f in out.values():
            await s.execute(delete(AuditLog).where(AuditLog.actor == f"family:{f.id}"))
            await s.execute(delete(Patient).where(Patient.id == p.id))
        await s.execute(delete(Doctor).where(Doctor.id == doctor.id))
        await s.commit()


async def test_family_sees_their_parent_summaries_only(families):
    (pa, fa), (pb, _) = families["a"], families["b"]
    async with client() as c:
        assert (await c.post("/api/family/login", json={"phone": fa.phone, "password": "wrong"})).status_code == 401
        r = await c.post("/api/family/login", json={"phone": fa.phone.replace("+91", "0"), "password": PASSWORD})
        assert r.status_code == 200 and c.cookies.get("nalam_family")
        me = (await c.get("/api/family/me")).json()
        assert [x["name"] for x in me["patients"]] == ["Test Parent A"]
        page = await c.get(f"/api/family/patients/{pa.id}")
        assert page.status_code == 200
        assert "sugar 128" in page.text and SECRET_WORDS not in page.text      # summaries, never the transcript
        assert page.json()["status"]["level"] == "ok"
        assert (await c.get(f"/api/family/patients/{pb.id}")).status_code == 404   # someone else's parent
        assert (await c.get("/api/family/live")).status_code == 200


async def test_family_and_doctor_sessions_never_mix(families):
    (pa, fa) = families["a"]
    family_token = make_token(fa.id, role="family")
    async with client(family_token) as c:
        assert (await c.get("/api/patients")).status_code == 401              # not a doctor
    async with client(make_token(fa.id)) as c:                                   # a doctor-role token for the same id
        assert (await c.get(f"/api/family/patients/{pa.id}")).status_code == 401


