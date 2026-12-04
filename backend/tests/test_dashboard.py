"""Doctor dashboard API: login, each doctor sees only their own patients, and the actions (alerts, questions,
symptoms, prescriptions, care plan, adaptations, scheduling a call). Needs Postgres + Redis. No LLM or speech credits."""

import uuid
from datetime import date

import httpx
import pytest
from sqlalchemy import delete, select

from app.api.auth import hash_password, make_token, read_token
from app.db import SessionLocal, create_tables
from app.main import app
from app.models import (Alert, AlertSource, AuditLog, CareTeam, Doctor, MedicationLog, Patient, Prescription, Symptom,
                        SymptomStatus, Ticket, Severity)
from app.services import doctor_assistant
from app.services.escalation import raise_alert

PASSWORD = "test-only-" + uuid.uuid4().hex[:8]


@pytest.fixture
async def clinic():
    """Two fictional doctors with one fictional patient each."""
    try:
        await create_tables()
    except Exception as e:  # pragma: no cover
        pytest.skip(f"database not available: {e}")
    ids = {}
    async with SessionLocal() as s:
        for key in ("a", "b"):
            d = Doctor(name=f"Dr. Test {key.upper()}", phone=f"+9197{uuid.uuid4().int % 10**8:08d}",
                       specialty="General Physician", password_hash=hash_password(PASSWORD))
            s.add(d)
            await s.flush()
            p = Patient(doctor_id=d.id, name=f"Test Patient {key.upper()}", phone=f"+9196{uuid.uuid4().int % 10**8:08d}",
                        year_of_birth=1950, language="ta", conditions=["Heart failure"])
            s.add(p)
            await s.flush()
            ids[key] = (d, p)
        pa = ids["a"][1]
        s.add(Prescription(patient_id=pa.id, prescribed_by=ids["a"][0].id, drug="Furosemide", dose="40 mg",
                           slots=["morning"], start_date=date.today()))
        s.add(Ticket(patient_id=pa.id, question="Can I drink coconut water?"))
        s.add(Symptom(patient_id=pa.id, description="ankle swelling", category="leg_swelling", severity=Severity.moderate))
        await raise_alert(s, patient_id=pa.id, level=2, reason="Weight up 2.2 kg in 3 days", source=AlertSource.anomaly,
                          dedupe_key=f"test:{pa.id}")
        await s.commit()
    yield ids
    async with SessionLocal() as s:
        for d, p in ids.values():
            await s.execute(delete(AuditLog).where(AuditLog.actor == f"doctor:{d.id}"))
            await s.execute(delete(Patient).where(Patient.id == p.id))   # the database cascades to their rows
        await s.commit()
        for d, _ in ids.values():
            await s.execute(delete(Doctor).where(Doctor.id == d.id))
        await s.commit()


def client(doctor=None) -> httpx.AsyncClient:
    c = httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test")
    if doctor:
        c.headers["Authorization"] = f"Bearer {make_token(doctor.id)}"
    return c


def test_tokens():
    d = uuid.uuid4()
    assert read_token(make_token(d)) == d
    assert read_token(make_token(d) + "x") is None                     # tampered
    assert read_token(make_token(d, now=0)) is None                     # expired


async def test_login_and_logout(clinic):
    doc = clinic["a"][0]
    async with client() as c:
        assert (await c.get("/api/patients")).status_code == 401       # not logged in
        bad = await c.post("/api/auth/login", json={"phone": doc.phone, "password": "wrong"})
        assert bad.status_code == 401
        unknown = await c.post("/api/auth/login", json={"phone": "+910000000000", "password": "x"})
        assert unknown.status_code == 401 and unknown.json() == bad.json()   # same answer as a wrong password
        ok = await c.post("/api/auth/login", json={"phone": doc.phone, "password": PASSWORD})
        assert ok.status_code == 200 and "nalam_session" in ok.cookies
        assert (await c.get("/api/auth/me")).json()["name"] == "Dr. Test A"
        assert (await c.get("/", follow_redirects=False)).status_code == 200   # the dashboard page


async def test_doctor_sees_only_own_patients(clinic):
    (da, pa), (db, pb) = clinic["a"], clinic["b"]
    async with client(da) as c:
        names = [p["name"] for p in (await c.get("/api/patients")).json()]
        assert "Test Patient A" in names and "Test Patient B" not in names
        assert (await c.get(f"/api/patients/{pb.id}")).status_code == 404          # other doctor's patient
        assert (await c.post(f"/api/patients/{pb.id}/care-notes", json={"note": "x"})).status_code == 404
        detail = (await c.get(f"/api/patients/{pa.id}")).json()
        assert detail["care_plan"]["readings"][0]["kind"] == "weight" and detail["symptoms"]
        assert all(t["patient_name"] != "Test Patient B" for t in (await c.get("/api/tickets")).json())
    # actions by an alert / question / symptom / medicine id: doctor B can't touch patient A's
    async with client(da) as c:
        a = (await c.get(f"/api/patients/{pa.id}")).json()
    async with client(db) as c:
        for url, body in ((f"/api/alerts/{a['alerts'][0]['id']}/acknowledge", {"resolve": True}),
                          (f"/api/tickets/{a['tickets'][0]['id']}/reply", {"reply": "x"}),
                          (f"/api/symptoms/{a['symptoms'][0]['id']}/status", {"status": "gone"}),
                          (f"/api/prescriptions/{a['prescriptions'][0]['id']}/stop", None)):
            assert (await c.post(url, json=body)).status_code == 404, url


async def test_alert_question_and_symptom_actions(clinic):
    da, pa = clinic["a"]
    async with client(da) as c:
        o = (await c.get("/api/overview")).json()
        assert o["alerts_open"].get("2", 0) >= 1 and o["questions_waiting"] >= 1
        alert = next(a for a in (await c.get("/api/alerts")).json() if a["patient_id"] == str(pa.id))
        r = await c.post(f"/api/alerts/{alert['id']}/acknowledge", json={"resolve": True, "note": "Called her, diuretic dose ok"})
        assert r.json()["status"] == "resolved"
        ticket = next(t for t in (await c.get("/api/tickets")).json() if t["patient_id"] == str(pa.id))
        r = await c.post(f"/api/tickets/{ticket['id']}/reply", json={"reply": "Half a glass is fine."})
        assert r.json()["status"] == "answered"
        sym = (await c.get(f"/api/patients/{pa.id}")).json()["symptoms"][0]
        assert (await c.post(f"/api/symptoms/{sym['id']}/status", json={"status": "gone"})).json()["status"] == "gone"
        assert (await c.get("/api/report")).status_code == 200
    async with SessionLocal() as s:
        a = await s.get(Alert, uuid.UUID(alert["id"]))
        assert a.acknowledged_by == da.id and a.details["doctor_note"].startswith("Called")
        assert (await s.get(Symptom, uuid.UUID(sym["id"]))).status == SymptomStatus.gone


async def test_prescription_change_is_versioned(clinic):
    da, pa = clinic["a"]
    async with client(da) as c:
        old = (await c.get(f"/api/patients/{pa.id}")).json()["prescriptions"][0]
        r = await c.post(f"/api/patients/{pa.id}/prescriptions", json={
            "drug": "Furosemide", "dose": "20 mg", "slots": ["morning"], "food_relation": "after_food", "replaces": old["id"]})
        assert r.status_code == 200
        rx = (await c.get(f"/api/patients/{pa.id}")).json()["prescriptions"]
        assert [x["dose"] for x in rx if x["is_active"]] == ["20 mg"] and any(not x["is_active"] for x in rx)


async def test_care_plan_adaptations_and_schedule(clinic):
    da, pa = clinic["a"]
    async with client(da) as c:
        plan = (await c.get(f"/api/patients/{pa.id}/care-plan")).json()["plan"]
        plan["readings"][0]["levels"]["*"] = {"value": {"target_high": 65}}
        plan["questions"].append({"id": "q_walk", "ask": "whether they walked today", "concern_if": "", "sign": None})
        r = await c.put(f"/api/patients/{pa.id}/care-plan", json={"plan": plan})
        assert r.json()["version"] == 1
        assert (await c.get(f"/api/patients/{pa.id}/care-plan")).json()["source"].startswith("saved")
        a = (await c.put(f"/api/patients/{pa.id}/adaptations", json={"hearing": True})).json()["adaptations"]
        assert a["hearing"] and "hearing" in a["set_by_doctor"]
        r = await c.post(f"/api/patients/{pa.id}/schedule-call", json={"minutes_from_now": 30, "reason": "check weight"})
        assert r.status_code == 200
        calls = (await c.get("/api/calls")).json()
        assert any(x["status"] == "scheduled" and x["patient_id"] == str(pa.id) for x in calls)


async def test_second_doctor_sees_all_but_changes_only_their_own(clinic):
    (_, pa), (db, _) = clinic["a"], clinic["b"]
    async with SessionLocal() as s:
        s.add(CareTeam(patient_id=pa.id, doctor_id=db.id, treats="Diabetes"))
        await s.commit()
    async with client(db) as c:
        row = next(x for x in (await c.get("/api/patients")).json() if x["id"] == str(pa.id))
        assert row["main_doctor"] == "Dr. Test A"
        detail = (await c.get(f"/api/patients/{pa.id}")).json()
        assert not detail["is_main_doctor"] and [d["name"] for d in detail["care_team"]] == ["Dr. Test A", "Dr. Test B"]
        a_rx = detail["prescriptions"][0]
        assert a_rx["prescribed_by"] == "Dr. Test A" and not a_rx["mine"]
        assert (await c.post(f"/api/prescriptions/{a_rx['id']}/stop")).status_code == 403          # Dr. A's medicine
        assert (await c.post(f"/api/patients/{pa.id}/prescriptions", json={
            "drug": "Furosemide", "dose": "20 mg", "replaces": a_rx["id"]})).status_code == 403
        mine = (await c.post(f"/api/patients/{pa.id}/prescriptions", json={"drug": "Metformin", "dose": "500 mg"})).json()
        assert (await c.post(f"/api/prescriptions/{mine['id']}/stop")).status_code == 200          # their own
        plan = (await c.get(f"/api/patients/{pa.id}/care-plan")).json()["plan"]
        assert (await c.put(f"/api/patients/{pa.id}/care-plan", json={"plan": plan})).status_code == 403
        assert any(x["patient_id"] == str(pa.id) for x in (await c.get("/api/alerts")).json())   # sees the alerts too


async def test_assistant_answers_from_the_records(clinic, monkeypatch):
    (da, pa), (db, _) = clinic["a"], clinic["b"]
    async with SessionLocal() as s:
        rx = await s.scalar(select(Prescription).where(Prescription.patient_id == pa.id))
        today = date.today()
        for day, taken in ((1, True), (2, False), (3, True), (4, True)):
            s.add(MedicationLog(patient_id=pa.id, prescription_id=rx.id, log_date=date.fromordinal(today.toordinal() - day),
                                slot="morning", taken=taken))
        await s.commit()
    sent = {}

    class FakeLLM:
        def __init__(self, prefer):
            pass

        async def chat(self, messages, **kw):
            sent["messages"] = messages
            return type("Msg", (), {"content": "She missed one morning dose this week."})(), "stub"

    monkeypatch.setattr(doctor_assistant, "LLM", FakeLLM)
    async with client(da) as c:
        r = await c.post(f"/api/patients/{pa.id}/assistant", json={
            "question": "Behaviour?", "history": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]})
        assert r.status_code == 200 and r.json()["answer"].startswith("She missed")
    records = sent["messages"][0]["content"]
    assert "Furosemide 40 mg" in records and "by Dr. Test A" in records      # medicines with who prescribed them
    assert "Tablets taken (last 30 days): 75% (3/4)" in records               # counted in code, not by the LLM
    assert "by weekday" not in records and "missed doses on each" not in records   # 4 days of data, last day taken
    assert "Weight up 2.2 kg" in records and "ankle swelling" in records
    assert [m["role"] for m in sent["messages"]] == ["system", "user", "assistant", "user"]
    async with client(db) as c:                                                # not their patient
        assert (await c.post(f"/api/patients/{pa.id}/assistant", json={"question": "x"})).status_code == 404


async def test_live_updates_show_a_call_as_it_happens_and_only_to_its_doctor(clinic):
    """The dashboard polls /api/live: a call in progress appears with its latest line, and new data changes `v`."""
    from datetime import datetime, timedelta, timezone

    from app.models import Channel, Conversation, ConversationStatus, Message, Role
    (da, pa), (db, _) = clinic["a"], clinic["b"]
    async with client(da) as c:
        before = (await c.get("/api/live")).json()
    assert before["calls"] == []
    async with SessionLocal() as s:
        conv = Conversation(patient_id=pa.id, channel=Channel.voice_outbound, status=ConversationStatus.in_progress)
        stale = Conversation(patient_id=pa.id, channel=Channel.voice_outbound, status=ConversationStatus.in_progress,
                             started_at=datetime.now(timezone.utc) - timedelta(hours=2))   # crashed long ago: not live
        s.add_all([conv, stale])
        await s.flush()
        s.add(Message(conversation_id=conv.id, role=Role.patient, text="காலையில சுகர் 140"))
        await s.commit()
    async with client(da) as c:
        now = (await c.get("/api/live")).json()
    assert now["v"] != before["v"]
    assert [x["conversation_id"] for x in now["calls"]] == [str(conv.id)]
    assert now["calls"][0]["last_line"] == {"role": "patient", "text": "காலையில சுகர் 140"}
    async with client(db) as c:                       # another doctor's patient: never shown
        assert (await c.get("/api/live")).json()["calls"] == []
