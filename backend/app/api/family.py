"""Family page API (app/web/family.html): a son or daughter sees how their parent is doing - call summaries, readings,
tablets, what the doctor was told and the doctor's answers. Never the call transcripts: what the parent said stays
between them and the clinic. A family member sees only the patients they are listed for (family_contacts), and every
view is written to the audit log."""

import uuid
from datetime import datetime, timedelta, timezone

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app import care_plans
from app.api.auth import (SESSION_SECONDS, _DUMMY_HASH, check_password, failed_login, make_token, read_token,
                          slow_down_guessing)
from app.config import settings
from app.db import get_session
from app.models import (
    Alert,
    AlertStatus,
    AuditLog,
    Channel,
    Conversation,
    ConversationStatus,
    Doctor,
    FamilyContact,
    MedicationLog,
    Patient,
    Reading,
    Symptom,
    SymptomStatus,
    Ticket,
    TicketStatus,
)
from app.services import live
from app.services.context import get_patient_context

router = APIRouter(prefix="/api/family", tags=["family"])
COOKIE = "nalam_family"
IST = timezone(timedelta(hours=5, minutes=30))


def _phone(raw: str) -> str:
    digits = "".join(ch for ch in raw if ch.isdigit())
    return f"+91{digits[-10:]}" if len(digits) >= 10 else raw.strip()


async def current_family(request: Request, s: AsyncSession = Depends(get_session)) -> FamilyContact:
    token = request.cookies.get(COOKIE)
    auth = request.headers.get("authorization", "")
    if not token and auth.lower().startswith("bearer "):
        token = auth[7:]
    contact_id = read_token(token, role="family")
    contact = await s.get(FamilyContact, contact_id) if contact_id else None
    if contact is None:
        raise HTTPException(401, "Please log in")
    return contact


def _their_patients(contact: FamilyContact):
    """Every patient this person is listed for (the same phone can be a family contact of both parents)."""
    return select(FamilyContact.patient_id).where(FamilyContact.phone == contact.phone)


class LoginIn(BaseModel):
    phone: str
    password: str


@router.post("/login")
async def login(body: LoginIn, response: Response, s: AsyncSession = Depends(get_session)):
    phone = _phone(body.phone)
    recent = slow_down_guessing(f"family:{phone}")
    contacts = (await s.scalars(select(FamilyContact).where(FamilyContact.phone == phone)
                                .order_by(FamilyContact.priority))).all()
    contact = next((c for c in contacts if c.password_hash), None)
    if not check_password(body.password, contact.password_hash if contact else _DUMMY_HASH) or contact is None:
        raise failed_login(f"family:{phone}", recent)
    s.add(AuditLog(actor=f"family:{contact.id}", action="login", entity="family_contact", entity_id=str(contact.id)))
    await s.commit()
    response.set_cookie(COOKIE, make_token(contact.id, role="family"), max_age=SESSION_SECONDS, httponly=True,
                        samesite="strict", secure=settings.cookie_secure)
    return {"ok": True}


@router.post("/logout")
async def logout(response: Response):
    response.delete_cookie(COOKIE)
    return {"ok": True}


@router.get("/me")
async def me(contact: FamilyContact = Depends(current_family), s: AsyncSession = Depends(get_session)):
    rows = (await s.execute(select(Patient, FamilyContact.relation).join(FamilyContact, FamilyContact.patient_id == Patient.id)
                            .where(FamilyContact.phone == contact.phone).order_by(Patient.name))).all()
    return {"name": contact.name, "patients": [{"id": p.id, "name": p.name, "your_relation": rel} for p, rel in rows]}


@router.get("/live")
async def live_updates(contact: FamilyContact = Depends(current_family), s: AsyncSession = Depends(get_session)):
    """Polled by the page: re-render when `v` changes. Calls in progress, without what is being said."""
    return await live.changes(s, _their_patients(contact), with_lines=False)


@router.get("/patients/{patient_id}")
async def parent(patient_id: uuid.UUID, contact: FamilyContact = Depends(current_family),
                 s: AsyncSession = Depends(get_session)):
    linked = await s.scalar(select(FamilyContact.id).where(FamilyContact.phone == contact.phone,
                                                           FamilyContact.patient_id == patient_id))
    p = await s.get(Patient, patient_id) if linked else None
    if p is None:
        raise HTTPException(404, "Not found")   # someone else's parent looks the same as a missing one
    s.add(AuditLog(actor=f"family:{contact.id}", action="view_patient", entity="patient", entity_id=str(p.id)))
    await s.commit()

    now = datetime.now(IST)
    context = await get_patient_context(s, p.id)
    plan = care_plans.plan_of(context)
    doctor = await s.get(Doctor, p.doctor_id)

    calls = (await s.scalars(select(Conversation).where(
        Conversation.patient_id == p.id, Conversation.channel != Channel.chat,
        Conversation.status.in_([ConversationStatus.completed, ConversationStatus.in_progress]))
        .order_by(Conversation.started_at.desc()).limit(7))).all()

    since = now - timedelta(days=14)
    readings = (await s.scalars(select(Reading).where(Reading.patient_id == p.id, Reading.measured_at >= since)
                                .order_by(Reading.measured_at))).all()
    by_kind: dict[str, dict] = {}
    for r in readings:
        d = plan.reading(r.kind)
        k = by_kind.setdefault(r.kind, {"kind": r.kind, "name": d.name() if d else r.kind, "unit": r.unit, "points": []})
        k["points"].append({"at": r.measured_at, "values": r.values, "level": r.level,
                            "status": r.status.value, "context": r.context})

    logs = (await s.scalars(select(MedicationLog).where(MedicationLog.patient_id == p.id,
                                                        MedicationLog.log_date >= (now - timedelta(days=6)).date()))).all()
    days = []
    for i in range(6, -1, -1):
        day = (now - timedelta(days=i)).date()
        rows = [x for x in logs if x.log_date == day]
        days.append({"date": day, "taken": sum(x.taken for x in rows), "doses": len(rows)})

    alerts = (await s.scalars(select(Alert).where(Alert.patient_id == p.id, Alert.level >= 2, Alert.created_at >= since)
                              .order_by(Alert.created_at.desc()))).all()
    open_alerts = [a for a in alerts if a.status == AlertStatus.open]
    top = max(open_alerts, key=lambda a: (a.level, a.created_at), default=None)
    if top and top.level >= 3:
        status = {"level": "urgent", "headline": f"Emergency alert: {top.reason}",
                  "advice": f"{p.name.split()[0]} was told to call 108 and their doctor has been informed. Please call "
                            f"{p.name.split()[0]} now."}
    elif top:
        status = {"level": "attention", "headline": top.reason,
                  "advice": f"{doctor.name} has been informed and will follow up."}
    else:
        status = {"level": "ok", "headline": "All looks fine", "advice": "Nothing needs the doctor's attention."}

    symptoms = (await s.scalars(select(Symptom).where(Symptom.patient_id == p.id, Symptom.status != SymptomStatus.gone)
                                .order_by(Symptom.reported_at.desc()).limit(5))).all()
    tickets = (await s.scalars(select(Ticket).where(Ticket.patient_id == p.id).order_by(Ticket.created_at.desc())
                               .limit(5))).all()
    return {
        "patient": {"id": p.id, "name": p.name, "first_name": p.name.split()[0], "age": now.year - p.year_of_birth,
                    "conditions": p.conditions, "doctor": doctor.name,
                    "call_window": [p.call_window_start.strftime("%H:%M"), p.call_window_end.strftime("%H:%M")]},
        "status": status,
        "calls": [{"id": c.id, "at": c.started_at, "status": c.status.value, "summary": c.summary,
                   "helpline": c.channel == Channel.voice_inbound} for c in calls],
        "readings": list(by_kind.values()),
        "tablets": days,
        "alerts": [{"level": a.level, "reason": a.reason, "at": a.created_at,
                    "doctor_has_seen": a.status != AlertStatus.open} for a in alerts],
        "symptoms": [{"description": x.description, "since": x.reported_at, "status": x.status.value} for x in symptoms],
        "questions": [{"question": t.question, "asked_at": t.created_at, "doctor_reply": t.doctor_reply,
                       "waiting": t.status == TicketStatus.open} for t in tickets],
    }
