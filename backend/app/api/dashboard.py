"""Doctor dashboard API (the web app in app/web/ uses it). Every route needs a logged-in doctor (api/auth.py) and only
shows or changes THAT doctor's patients; every change is written to the audit log."""

import uuid
from datetime import date, datetime, timedelta, timezone
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field
from sqlalchemy import Integer, cast, func, or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from app import care_plans
from app.api.auth import current_doctor
from app.db import get_session
from app.models import (
    Alert,
    AlertStatus,
    AuditLog,
    CareNote,
    CarePlan,
    CareTeam,
    Channel,
    Conversation,
    ConversationStatus,
    Doctor,
    DoseSlot,
    FamilyContact,
    FoodRelation,
    MedicationLog,
    Message,
    Notification,
    Patient,
    Prescription,
    Reading,
    Symptom,
    SymptomStatus,
    Ticket,
    TicketStatus,
)
from app.services import live
from app.services.context import get_patient_context, invalidate_context
from app.services.monitoring import run_anomaly_checks

router = APIRouter(prefix="/api", tags=["dashboard"])
IST = timezone(timedelta(hours=5, minutes=30))


# ---------- helpers ----------

def _reading(r: Reading) -> dict:
    return {
        "id": r.id, "kind": r.kind, "values": r.values, "unit": r.unit, "context": r.context, "status": r.status.value,
        "level": r.level, "source": r.source.value, "measured_at": r.measured_at, "conversation_id": r.conversation_id,
    }


def _alert(a: Alert, patient_name: str | None = None) -> dict:
    return {
        "id": a.id, "patient_id": a.patient_id, "patient_name": patient_name, "level": a.level, "reason": a.reason,
        "source": a.source.value, "status": a.status.value, "details": a.details, "conversation_id": a.conversation_id,
        "created_at": a.created_at, "acknowledged_at": a.acknowledged_at,
    }


def _ticket(t: Ticket, patient_name: str | None = None) -> dict:
    return {"id": t.id, "patient_id": t.patient_id, "patient_name": patient_name, "question": t.question,
            "reason": t.reason, "status": t.status.value, "doctor_reply": t.doctor_reply, "created_at": t.created_at,
            "answered_at": t.answered_at, "reply_told_at": t.reply_told_at, "conversation_id": t.conversation_id}


def _audit(s: AsyncSession, doctor: Doctor, action: str, entity: str, entity_id) -> None:
    s.add(AuditLog(actor=f"doctor:{doctor.id}", action=action, entity=entity, entity_id=str(entity_id)))


def _mine(doctor: Doctor):
    """Ids of the patients this doctor treats: as their main doctor or as part of their care team."""
    return select(Patient.id).where(or_(Patient.doctor_id == doctor.id, Patient.id.in_(
        select(CareTeam.patient_id).where(CareTeam.doctor_id == doctor.id))))


async def _own_patient(s: AsyncSession, patient_id: uuid.UUID, doctor: Doctor) -> Patient:
    p = await s.get(Patient, patient_id)
    if p is None or (p.doctor_id != doctor.id and not await s.scalar(
            select(CareTeam.id).where(CareTeam.patient_id == p.id, CareTeam.doctor_id == doctor.id))):
        raise HTTPException(404, "Patient not found")   # a patient you don't treat looks the same as a missing one
    return p


def _own_prescription(rx: Prescription, doctor: Doctor) -> None:
    if rx.prescribed_by != doctor.id:
        raise HTTPException(403, "Prescribed by another doctor: you can see it but not change it")


def _today_start() -> datetime:
    return datetime.combine(datetime.now(IST).date(), datetime.min.time(), tzinfo=IST)


# ---------- overview / today ----------

@router.get("/overview")
async def overview(s: AsyncSession = Depends(get_session), doctor: Doctor = Depends(current_doctor)):
    """The numbers at the top of the Today page."""
    mine = _mine(doctor)
    alerts = dict((await s.execute(
        select(Alert.level, func.count()).where(Alert.patient_id.in_(mine), Alert.status == AlertStatus.open)
        .group_by(Alert.level))).all())
    calls = dict((await s.execute(
        select(Conversation.status, func.count()).where(Conversation.patient_id.in_(mine),
                                                        Conversation.started_at >= _today_start(),
                                                        Conversation.channel != Channel.chat)
        .group_by(Conversation.status))).all())
    open_tickets = await s.scalar(select(func.count()).select_from(Ticket).where(
        Ticket.patient_id.in_(mine), Ticket.status == TicketStatus.open))
    since = datetime.now(IST).date() - timedelta(days=6)
    adherence = await s.scalar(select(func.avg(cast(MedicationLog.taken, Integer))).where(
        MedicationLog.patient_id.in_(mine), MedicationLog.log_date >= since))
    return {
        "doctor": {"id": doctor.id, "name": doctor.name, "specialty": doctor.specialty},
        "patients": await s.scalar(select(func.count()).select_from(Patient).where(Patient.id.in_(mine))),
        "alerts_open": {str(k): v for k, v in alerts.items()},
        "calls_today": {k.value if hasattr(k, "value") else str(k): v for k, v in calls.items()},
        "questions_waiting": open_tickets or 0,
        "adherence_7d": round(float(adherence) * 100) if adherence is not None else None,
    }


@router.get("/live")
async def live_updates(s: AsyncSession = Depends(get_session), doctor: Doctor = Depends(current_doctor)):
    """Polled by the dashboard every few seconds: re-render when `v` changes; `calls` = calls happening right now."""
    return await live.changes(s, _mine(doctor))


@router.get("/patients")
async def patients(s: AsyncSession = Depends(get_session), doctor: Doctor = Depends(current_doctor)):
    """Patient list with risk, open alerts, latest readings and 7-day adherence - in 5 queries, not N+1."""
    pts = (await s.scalars(select(Patient).where(Patient.id.in_(_mine(doctor))).order_by(Patient.name))).all()
    ids = [p.id for p in pts]
    if not ids:
        return []

    alerts = {r.patient_id: r for r in (await s.execute(
        select(Alert.patient_id, func.count().label("n"), func.max(Alert.level).label("max_level"))
        .where(Alert.patient_id.in_(ids), Alert.status == AlertStatus.open).group_by(Alert.patient_id)
    )).all()}

    latest = (await s.scalars(
        select(Reading).where(Reading.patient_id.in_(ids))
        .distinct(Reading.patient_id, Reading.kind).order_by(Reading.patient_id, Reading.kind, Reading.measured_at.desc())
    )).all()
    latest_by: dict = {}
    for r in latest:
        latest_by.setdefault(r.patient_id, {})[r.kind] = _reading(r)

    since = datetime.now(IST).date() - timedelta(days=6)
    adherence = {r.patient_id: r.rate for r in (await s.execute(
        select(MedicationLog.patient_id, func.avg(cast(MedicationLog.taken, Integer)).label("rate"))
        .where(MedicationLog.patient_id.in_(ids), MedicationLog.log_date >= since).group_by(MedicationLog.patient_id)
    )).all()}

    last_contact = {r.patient_id: r.at for r in (await s.execute(
        select(Conversation.patient_id, func.max(Conversation.started_at).label("at"))
        .where(Conversation.patient_id.in_(ids), Conversation.status.in_(["completed", "in_progress"]))
        .group_by(Conversation.patient_id)
    )).all()}

    waiting = dict((await s.execute(
        select(Ticket.patient_id, func.count()).where(Ticket.patient_id.in_(ids), Ticket.status == TicketStatus.open)
        .group_by(Ticket.patient_id))).all())

    main_names = dict((await s.execute(select(Doctor.id, Doctor.name).where(
        Doctor.id.in_({p.doctor_id for p in pts})))).all())
    now_year = datetime.now(IST).year
    out = []
    for p in pts:
        a = alerts.get(p.id)
        adapt = p.adaptations or {}
        out.append({
            "id": p.id, "name": p.name, "age": now_year - p.year_of_birth, "gender": p.gender,
            "language": p.language.value, "conditions": p.conditions, "risk_level": p.risk_level.value,
            "open_alerts": a.n if a else 0, "max_alert_level": a.max_level if a else None,
            "latest_readings": latest_by.get(p.id, {}),
            "adherence_7d": round(float(adherence[p.id]) * 100) if p.id in adherence else None,
            "last_contact": last_contact.get(p.id), "questions_waiting": waiting.get(p.id, 0),
            "main_doctor": None if p.doctor_id == doctor.id else main_names.get(p.doctor_id),
            "badges": [b for b, on in (("hard of hearing", adapt.get("hearing")), ("needs time", adapt.get("more_time")))
                       if on],
        })
    risk_rank = {"high": 0, "medium": 1, "low": 2}
    return sorted(out, key=lambda x: (-(x["max_alert_level"] or 0), risk_rank[x["risk_level"]], x["name"]))


# ---------- one patient ----------

@router.get("/patients/{patient_id}")
async def patient_detail(patient_id: uuid.UUID, s: AsyncSession = Depends(get_session),
                         doctor: Doctor = Depends(current_doctor)):
    p = await _own_patient(s, patient_id, doctor)
    family = (await s.scalars(select(FamilyContact).where(FamilyContact.patient_id == p.id)
                              .order_by(FamilyContact.priority))).all()
    team = [(await s.get(Doctor, p.doctor_id), "main doctor")] + [(d, t) for d, t in (await s.execute(
        select(Doctor, CareTeam.treats).join(CareTeam, CareTeam.doctor_id == Doctor.id)
        .where(CareTeam.patient_id == p.id).order_by(Doctor.name))).all()]
    names = {d.id: d.name for d, _ in team}
    rx = (await s.scalars(select(Prescription).where(Prescription.patient_id == p.id)
                          .order_by(Prescription.is_active.desc(), Prescription.start_date.desc()))).all()
    alerts = (await s.scalars(select(Alert).where(Alert.patient_id == p.id).order_by(Alert.created_at.desc())
                              .limit(30))).all()
    tickets = (await s.scalars(select(Ticket).where(Ticket.patient_id == p.id).order_by(Ticket.created_at.desc())
                               .limit(20))).all()
    since = datetime.now(IST).date() - timedelta(days=13)
    logs = (await s.scalars(select(MedicationLog).where(MedicationLog.patient_id == p.id,
                                                        MedicationLog.log_date >= since))).all()
    rx_names = {r.id: r.drug for r in rx}
    notes = (await s.scalars(select(CareNote).where(CareNote.patient_id == p.id, CareNote.is_active)
                             .order_by(CareNote.created_at.desc()))).all()
    symptoms = (await s.scalars(select(Symptom).where(Symptom.patient_id == p.id)
                                .order_by(Symptom.reported_at.desc()).limit(30))).all()
    answered = (await s.scalars(select(Conversation).where(Conversation.patient_id == p.id,
                                                          Conversation.care_answers.is_not(None))
                                .order_by(Conversation.started_at.desc()).limit(10))).all()
    context = await get_patient_context(s, p.id)
    stored_plan = await s.scalar(select(CarePlan).where(CarePlan.patient_id == p.id, CarePlan.is_active))

    _audit(s, doctor, "view_patient", "patient", p.id)
    await s.commit()

    return {
        "id": p.id, "name": p.name, "age": datetime.now(IST).year - p.year_of_birth, "gender": p.gender,
        "phone": p.phone, "language": p.language.value, "conditions": p.conditions, "risk_level": p.risk_level.value,
        "call_window": f"{p.call_window_start:%H:%M}-{p.call_window_end:%H:%M}", "consent_given_at": p.consent_given_at,
        "doctor": {"id": doctor.id, "name": doctor.name, "specialty": doctor.specialty},
        "is_main_doctor": p.doctor_id == doctor.id,
        "care_team": [{"id": d.id, "name": d.name, "specialty": d.specialty, "treats": t, "me": d.id == doctor.id}
                      for d, t in team],
        "family": [{"name": f.name, "relation": f.relation, "phone": f.phone, "priority": f.priority} for f in family],
        "prescriptions": [{
            "id": r.id, "drug": r.drug, "dose": r.dose, "slots": r.slots, "food_relation": r.food_relation.value,
            "tablet_description": r.tablet_description, "purpose": r.purpose, "instructions": r.instructions,
            "start_date": r.start_date, "end_date": r.end_date, "is_active": r.is_active,
            "prescribed_by": names.get(r.prescribed_by, "another doctor"), "mine": r.prescribed_by == doctor.id,
        } for r in rx],
        "alerts": [_alert(a) for a in alerts],
        "tickets": [_ticket(t) for t in tickets],
        "adherence": [{"date": lg.log_date, "slot": lg.slot.value, "drug": rx_names.get(lg.prescription_id),
                       "taken": lg.taken} for lg in sorted(logs, key=lambda lg: (lg.log_date, lg.slot.value))],
        "care_notes": [{"id": n.id, "note": n.note, "source": n.source, "created_at": n.created_at} for n in notes],
        "symptoms": [{"id": x.id, "description": x.description, "category": x.category, "severity": x.severity.value,
                      "status": x.status.value, "reported_at": x.reported_at, "last_checked_at": x.last_checked_at,
                      "resolved_at": x.resolved_at, "sbar": (x.assessment or {}).get("sbar"),
                      "level": (x.assessment or {}).get("level"), "follow_ups": (x.assessment or {}).get("follow_ups", [])}
                     for x in symptoms],
        "care_plan": context.get("care_plan"),
        "care_plan_source": f"saved by the doctor (version {stored_plan.version})" if stored_plan
                            else "templates for their conditions",
        "care_answers": [{"call": c.started_at, "answers": c.care_answers} for c in answered],
        "adaptations": p.adaptations or {},
        "usual_signs": context.get("usual_signs", []),
    }


@router.get("/patients/{patient_id}/readings")
async def patient_readings(patient_id: uuid.UUID, days: int = Query(30, ge=1, le=365), kind: str | None = None,
                           s: AsyncSession = Depends(get_session), doctor: Doctor = Depends(current_doctor)):
    await _own_patient(s, patient_id, doctor)
    since = datetime.now(timezone.utc) - timedelta(days=days)
    q = select(Reading).where(Reading.patient_id == patient_id, Reading.measured_at >= since)
    if kind:
        q = q.where(Reading.kind == kind)
    return [_reading(r) for r in (await s.scalars(q.order_by(Reading.measured_at))).all()]


@router.get("/patients/{patient_id}/conversations")
async def patient_conversations(patient_id: uuid.UUID, s: AsyncSession = Depends(get_session),
                                doctor: Doctor = Depends(current_doctor)):
    await _own_patient(s, patient_id, doctor)
    rows = (await s.scalars(select(Conversation).where(Conversation.patient_id == patient_id)
                            .order_by(Conversation.started_at.desc()).limit(50))).all()
    return [_call_row(c) for c in rows]


@router.post("/patients/{patient_id}/check")
async def check_patient(patient_id: uuid.UUID, s: AsyncSession = Depends(get_session),
                        doctor: Doctor = Depends(current_doctor)):
    await _own_patient(s, patient_id, doctor)
    alerts = await run_anomaly_checks(s, patient_id)
    await s.commit()
    return {"new_alerts": [_alert(a) for a in alerts]}


class NoteIn(BaseModel):
    note: str = Field(min_length=1, max_length=200)


@router.post("/patients/{patient_id}/care-notes")
async def add_care_note(patient_id: uuid.UUID, body: NoteIn, s: AsyncSession = Depends(get_session),
                        doctor: Doctor = Depends(current_doctor)):
    await _own_patient(s, patient_id, doctor)
    note = CareNote(patient_id=patient_id, note=body.note.strip()[:200], source="doctor")
    s.add(note)
    _audit(s, doctor, "add_care_note", "patient", patient_id)
    await s.commit()
    await invalidate_context(patient_id)
    return {"id": note.id}


@router.delete("/care-notes/{note_id}")
async def remove_care_note(note_id: uuid.UUID, s: AsyncSession = Depends(get_session),
                           doctor: Doctor = Depends(current_doctor)):
    note = await s.get(CareNote, note_id)
    if note is None:
        raise HTTPException(404, "Note not found")
    await _own_patient(s, note.patient_id, doctor)
    note.is_active = False   # kept for the audit trail; the agent no longer sees it
    _audit(s, doctor, "remove_care_note", "care_note", note_id)
    await s.commit()
    await invalidate_context(note.patient_id)
    return {"removed": True}


class SymptomStatusIn(BaseModel):
    status: SymptomStatus


@router.post("/symptoms/{symptom_id}/status")
async def set_symptom_status(symptom_id: uuid.UUID, body: SymptomStatusIn, s: AsyncSession = Depends(get_session),
                             doctor: Doctor = Depends(current_doctor)):
    """The doctor closes a symptom (or reopens it): the agent stops / starts asking about it on the next calls."""
    sym = await s.get(Symptom, symptom_id)
    if sym is None:
        raise HTTPException(404, "Symptom not found")
    await _own_patient(s, sym.patient_id, doctor)
    sym.status = body.status
    sym.resolved_at = datetime.now(timezone.utc) if body.status == SymptomStatus.gone else None
    _audit(s, doctor, f"symptom_{body.status.value}", "symptom", symptom_id)
    await s.commit()
    await invalidate_context(sym.patient_id)
    return {"id": sym.id, "status": sym.status.value}


# ---------- prescriptions (versioned: never edited in place) ----------

class PrescriptionIn(BaseModel):
    drug: str = Field(min_length=2, max_length=120)
    dose: str = Field(min_length=1, max_length=60)
    slots: list[DoseSlot] = []
    food_relation: FoodRelation = FoodRelation.after_food
    tablet_description: str = ""
    purpose: str = ""
    instructions: str = ""
    replaces: uuid.UUID | None = None   # a dose change: the old row is ended, this one starts today


@router.post("/patients/{patient_id}/prescriptions")
async def add_prescription(patient_id: uuid.UUID, body: PrescriptionIn, s: AsyncSession = Depends(get_session),
                           doctor: Doctor = Depends(current_doctor)):
    await _own_patient(s, patient_id, doctor)
    today = datetime.now(IST).date()
    if body.replaces:
        old = await s.get(Prescription, body.replaces)
        if old is None or old.patient_id != patient_id:
            raise HTTPException(404, "Prescription not found")
        _own_prescription(old, doctor)
        old.is_active, old.end_date = False, today
    rx = Prescription(patient_id=patient_id, prescribed_by=doctor.id, drug=body.drug.strip(), dose=body.dose.strip(),
                      slots=[sl.value for sl in body.slots], food_relation=body.food_relation,
                      tablet_description=body.tablet_description.strip(), purpose=body.purpose.strip(),
                      instructions=body.instructions.strip(), start_date=today)
    s.add(rx)
    await s.flush()
    _audit(s, doctor, "change_prescription" if body.replaces else "add_prescription", "prescription", rx.id)
    await s.commit()
    await invalidate_context(patient_id)
    return {"id": rx.id}


@router.post("/prescriptions/{rx_id}/stop")
async def stop_prescription(rx_id: uuid.UUID, s: AsyncSession = Depends(get_session),
                            doctor: Doctor = Depends(current_doctor)):
    rx = await s.get(Prescription, rx_id)
    if rx is None:
        raise HTTPException(404, "Prescription not found")
    await _own_patient(s, rx.patient_id, doctor)
    _own_prescription(rx, doctor)
    rx.is_active, rx.end_date = False, datetime.now(IST).date()
    _audit(s, doctor, "stop_prescription", "prescription", rx.id)
    await s.commit()
    await invalidate_context(rx.patient_id)
    return {"stopped": True}


# ---------- care plan and adaptations ----------

@router.get("/care-plan-templates")
async def care_plan_templates(doctor: Doctor = Depends(current_doctor)):
    """Starting points for a doctor writing a care plan (app/care_plans/templates)."""
    return {key: t.model_dump(mode="json") for key, t in care_plans.templates().items()}


@router.get("/patients/{patient_id}/care-plan")
async def get_care_plan(patient_id: uuid.UUID, s: AsyncSession = Depends(get_session),
                        doctor: Doctor = Depends(current_doctor)):
    p = await _own_patient(s, patient_id, doctor)
    stored = await s.scalar(select(CarePlan).where(CarePlan.patient_id == p.id, CarePlan.is_active))
    plan = care_plans.Plan(**stored.plan) if stored else care_plans.from_conditions(p.conditions)
    return {"source": f"saved (version {stored.version})" if stored else "templates for their conditions",
            "plan": plan.model_dump(mode="json")}


class CarePlanBody(BaseModel):
    plan: care_plans.Plan


@router.put("/patients/{patient_id}/care-plan")
async def put_care_plan(patient_id: uuid.UUID, body: CarePlanBody, s: AsyncSession = Depends(get_session),
                        doctor: Doctor = Depends(current_doctor)):
    """Save a new version (the old one is kept, inactive). Validated: unknown fields or bad limits are refused."""
    p = await _own_patient(s, patient_id, doctor)
    if p.doctor_id != doctor.id:
        raise HTTPException(403, "Only the patient's main doctor changes the care plan")
    for r in body.plan.readings:
        if not r.fields or any(f not in r.valid for f in r.fields):
            raise HTTPException(422, f"reading '{r.kind}': every field needs a valid range")
    old = await s.scalar(select(CarePlan).where(CarePlan.patient_id == p.id, CarePlan.is_active))
    version = (old.version + 1) if old else 1
    if old:
        old.is_active = False
        await s.flush()
    s.add(CarePlan(patient_id=p.id, version=version, plan=body.plan.model_dump(mode="json"), created_by=doctor.id))
    _audit(s, doctor, "save_care_plan", "patient", p.id)
    await s.commit()
    await invalidate_context(p.id)
    return {"saved": True, "version": version}


class AdaptationsBody(BaseModel):
    """What the doctor sets is never changed by a call (voice/adapt.py). Omitted fields are left as they are."""
    hearing: bool | None = None
    more_time: bool | None = None
    cannot_measure: dict[str, str | None] | None = None   # kind -> ISO date, or null = can measure again


@router.get("/patients/{patient_id}/adaptations")
async def get_adaptations(patient_id: uuid.UUID, s: AsyncSession = Depends(get_session),
                          doctor: Doctor = Depends(current_doctor)):
    from app.voice import adapt
    p = await _own_patient(s, patient_id, doctor)
    ctx = await get_patient_context(s, patient_id)
    return {"adaptations": p.adaptations or {}, "voice": adapt.settings_for(p.adaptations),
            "usual_signs": ctx.get("usual_signs", [])}


@router.put("/patients/{patient_id}/adaptations")
async def put_adaptations(patient_id: uuid.UUID, body: AdaptationsBody, s: AsyncSession = Depends(get_session),
                          doctor: Doctor = Depends(current_doctor)):
    from app.voice import adapt
    await _own_patient(s, patient_id, doctor)
    _audit(s, doctor, "set_adaptations", "patient", patient_id)
    await s.commit()
    return {"adaptations": await adapt.update(patient_id, body.model_dump(exclude_none=True), source="doctor")}


# ---------- calls ----------

def _call_row(c: Conversation, patient_name: str | None = None, alerts: int = 0, max_level: int | None = None) -> dict:
    return {"id": c.id, "patient_id": c.patient_id, "patient_name": patient_name, "channel": c.channel.value,
            "status": c.status.value, "started_at": c.started_at, "ended_at": c.ended_at,
            "scheduled_for": c.scheduled_for, "summary": c.summary,
            "risk_level": c.risk_level.value if c.risk_level else None, "alerts": alerts, "max_alert_level": max_level}


@router.get("/calls")
async def calls(days: int = Query(7, ge=1, le=90), s: AsyncSession = Depends(get_session),
                doctor: Doctor = Depends(current_doctor)):
    """Recent calls and chats of this doctor's patients (and scheduled callbacks), with their alerts."""
    since = datetime.now(timezone.utc) - timedelta(days=days)
    rows = (await s.execute(
        select(Conversation, Patient.name).join(Patient, Patient.id == Conversation.patient_id)
        .where(Patient.id.in_(_mine(doctor)), Conversation.started_at >= since)
        .order_by(Conversation.started_at.desc()).limit(200))).all()
    ids = [c.id for c, _ in rows]
    stats = {r.conversation_id: r for r in (await s.execute(
        select(Alert.conversation_id, func.count().label("n"), func.max(Alert.level).label("lvl"))
        .where(Alert.conversation_id.in_(ids)).group_by(Alert.conversation_id))).all()} if ids else {}
    return [_call_row(c, name, stats[c.id].n if c.id in stats else 0, stats[c.id].lvl if c.id in stats else None)
            for c, name in rows]


@router.get("/conversations/{conversation_id}")
async def conversation(conversation_id: uuid.UUID, s: AsyncSession = Depends(get_session),
                       doctor: Doctor = Depends(current_doctor)):
    """One call for review: transcript, summary, and what happened in it (alerts, readings saved, symptom checks,
    questions for the doctor, answers to the care-plan questions)."""
    c = await s.get(Conversation, conversation_id)
    if c is None:
        raise HTTPException(404, "Conversation not found")
    p = await _own_patient(s, c.patient_id, doctor)
    msgs = (await s.scalars(select(Message).where(Message.conversation_id == c.id).order_by(Message.created_at))).all()
    alerts = (await s.scalars(select(Alert).where(Alert.conversation_id == c.id).order_by(Alert.created_at))).all()
    readings = (await s.scalars(select(Reading).where(Reading.conversation_id == c.id)
                                .order_by(Reading.measured_at))).all()
    symptoms = (await s.scalars(select(Symptom).where(Symptom.conversation_id == c.id))).all()
    tickets = (await s.scalars(select(Ticket).where(Ticket.conversation_id == c.id))).all()
    _audit(s, doctor, "view_call", "conversation", c.id)
    await s.commit()
    return {**_call_row(c, p.name), "extracted": c.extracted, "recording_url": c.recording_url,
            "care_answers": c.care_answers or [], "voice_notes": c.voice_notes or [],
            "messages": [{"role": m.role.value, "text": m.text, "language": m.language, "at": m.created_at} for m in msgs],
            "alerts": [_alert(a, p.name) for a in alerts], "readings": [_reading(r) for r in readings],
            "symptoms": [{"id": x.id, "description": x.description, "severity": x.severity.value,
                          "sbar": (x.assessment or {}).get("sbar")} for x in symptoms],
            "tickets": [_ticket(t, p.name) for t in tickets]}


class CallbackIn(BaseModel):
    minutes_from_now: int = Field(30, ge=5, le=7 * 24 * 60)
    reason: str = Field("Doctor asked for a call", max_length=200)


@router.post("/patients/{patient_id}/schedule-call")
async def schedule_call(patient_id: uuid.UUID, body: CallbackIn, s: AsyncSession = Depends(get_session),
                        doctor: Doctor = Depends(current_doctor)):
    """Book a check-in call (the call scheduler places it; with no scheduler running it shows as scheduled)."""
    await _own_patient(s, patient_id, doctor)
    when = datetime.now(timezone.utc) + timedelta(minutes=body.minutes_from_now)
    c = Conversation(patient_id=patient_id, channel=Channel.voice_outbound, status=ConversationStatus.scheduled,
                     scheduled_for=when, started_at=when, summary=f"Scheduled by {doctor.name}: {body.reason}")
    s.add(c)
    await s.flush()
    _audit(s, doctor, "schedule_call", "conversation", c.id)
    await s.commit()
    return {"id": c.id, "scheduled_for": when}


# ---------- alerts ----------

@router.get("/alerts")
async def alerts(status: str = Query("open", pattern="^(open|acknowledged|resolved|all)$"), limit: int = Query(100, le=500),
                 s: AsyncSession = Depends(get_session), doctor: Doctor = Depends(current_doctor)):
    q = (select(Alert, Patient.name).join(Patient, Patient.id == Alert.patient_id)
         .where(Patient.id.in_(_mine(doctor))).order_by(Alert.level.desc(), Alert.created_at.desc()).limit(limit))
    if status != "all":
        q = q.where(Alert.status == AlertStatus(status))
    rows = (await s.execute(q)).all()
    ids = [a.id for a, _ in rows]
    told = {}
    if ids:
        for n in (await s.scalars(select(Notification).where(Notification.alert_id.in_(ids)))).all():
            told.setdefault(n.alert_id, []).append({"to": n.recipient_name, "channel": n.channel.value,
                                                    "status": n.status.value})
    return [_alert(a, name) | {"notified": told.get(a.id, [])} for a, name in rows]


class Ack(BaseModel):
    resolve: bool = False
    note: str = Field("", max_length=300)


@router.post("/alerts/{alert_id}/acknowledge")
async def acknowledge(alert_id: uuid.UUID, body: Ack, s: AsyncSession = Depends(get_session),
                      doctor: Doctor = Depends(current_doctor)):
    a = await s.get(Alert, alert_id)
    if a is None:
        raise HTTPException(404, "Alert not found")
    await _own_patient(s, a.patient_id, doctor)
    a.status = AlertStatus.resolved if body.resolve else AlertStatus.acknowledged
    a.acknowledged_by, a.acknowledged_at = doctor.id, datetime.now(timezone.utc)
    if body.note.strip():
        a.details = {**(a.details or {}), "doctor_note": body.note.strip()}
    _audit(s, doctor, "resolve_alert" if body.resolve else "ack_alert", "alert", a.id)
    await s.commit()
    return _alert(a)


# ---------- inbox: questions waiting for the doctor ----------

@router.get("/tickets")
async def tickets(status: str = Query("open", pattern="^(open|answered|all)$"), s: AsyncSession = Depends(get_session),
                  doctor: Doctor = Depends(current_doctor)):
    q = (select(Ticket, Patient.name).join(Patient, Patient.id == Ticket.patient_id)
         .where(Patient.id.in_(_mine(doctor))).order_by(Ticket.created_at.desc()))
    if status == "open":
        q = q.where(Ticket.status == TicketStatus.open)
    elif status == "answered":   # answered or closed
        q = q.where(Ticket.status != TicketStatus.open)
    return [_ticket(t, name) for t, name in (await s.execute(q)).all()]


class Reply(BaseModel):
    reply: str = Field(min_length=1, max_length=1000)


@router.post("/tickets/{ticket_id}/reply")
async def reply_ticket(ticket_id: uuid.UUID, body: Reply, s: AsyncSession = Depends(get_session),
                       doctor: Doctor = Depends(current_doctor)):
    """The agent tells the patient this reply on the next call (and marks it told)."""
    t = await s.get(Ticket, ticket_id)
    if t is None:
        raise HTTPException(404, "Ticket not found")
    await _own_patient(s, t.patient_id, doctor)
    t.doctor_reply, t.status = body.reply.strip(), TicketStatus.answered
    t.answered_by, t.answered_at = doctor.id, datetime.now(timezone.utc)
    _audit(s, doctor, "reply_ticket", "ticket", t.id)
    await s.commit()
    await invalidate_context(t.patient_id)  # the agent can now relay the doctor's answer
    return _ticket(t)


@router.post("/tickets/{ticket_id}/close")
async def close_ticket(ticket_id: uuid.UUID, s: AsyncSession = Depends(get_session),
                       doctor: Doctor = Depends(current_doctor)):
    """Close without a reply to relay (e.g. answered in person)."""
    t = await s.get(Ticket, ticket_id)
    if t is None:
        raise HTTPException(404, "Ticket not found")
    await _own_patient(s, t.patient_id, doctor)
    t.status = TicketStatus.closed
    _audit(s, doctor, "close_ticket", "ticket", t.id)
    await s.commit()
    await invalidate_context(t.patient_id)
    return _ticket(t)


# ---------- notifications sent ----------

@router.get("/notifications")
async def notifications(limit: int = Query(50, le=200), s: AsyncSession = Depends(get_session),
                        doctor: Doctor = Depends(current_doctor)):
    rows = (await s.execute(
        select(Notification, Patient.name).join(Alert, Alert.id == Notification.alert_id)
        .join(Patient, Patient.id == Alert.patient_id).where(Patient.id.in_(_mine(doctor)))
        .order_by(Notification.created_at.desc()).limit(limit))).all()
    return [{"id": n.id, "alert_id": n.alert_id, "patient_name": name, "channel": n.channel.value,
             "to": n.recipient_name, "phone": n.recipient_phone, "body": n.body, "status": n.status.value,
             "created_at": n.created_at} for n, name in rows]


# ---------- daily report ----------

@router.get("/report")
async def daily_report(day: date | None = None, s: AsyncSession = Depends(get_session),
                       doctor: Doctor = Depends(current_doctor)):
    """The doctor's daily report: everything level 1 and up from one day, grouped by patient."""
    day = day or datetime.now(IST).date()
    start = datetime.combine(day, datetime.min.time(), tzinfo=IST)
    rows = (await s.execute(
        select(Alert, Patient.name).join(Patient, Patient.id == Alert.patient_id)
        .where(Patient.id.in_(_mine(doctor)), Alert.created_at >= start, Alert.created_at < start + timedelta(days=1))
        .order_by(Patient.name, Alert.level.desc()))).all()
    grouped: dict = {}
    for a, name in rows:
        grouped.setdefault(str(a.patient_id), {"patient_id": a.patient_id, "patient_name": name, "alerts": []})
        grouped[str(a.patient_id)]["alerts"].append(_alert(a, name))
    return {"day": day, "patients": list(grouped.values())}


# ---------- the doctor's assistant (services/doctor_assistant.py) ----------

class Turn(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(max_length=6000)


class AskIn(BaseModel):
    question: str = Field(min_length=1, max_length=1000)
    history: list[Turn] = Field(default_factory=list, max_length=12)


@router.post("/patients/{patient_id}/assistant")
async def ask_assistant(patient_id: uuid.UUID, body: AskIn, s: AsyncSession = Depends(get_session),
                        doctor: Doctor = Depends(current_doctor)):
    """Ask about this patient: a summary, what changed, a behaviour analysis... answered from their records."""
    from app.agent.llm import LLMUnavailable
    from app.services import doctor_assistant
    p = await _own_patient(s, patient_id, doctor)
    _audit(s, doctor, "ask_assistant", "patient", p.id)
    await s.commit()
    try:
        answer, provider = await doctor_assistant.ask(s, p, body.question.strip(), [t.model_dump() for t in body.history])
    except LLMUnavailable:
        raise HTTPException(503, "The assistant is busy right now - try again in a minute")
    return {"answer": answer, "provider": provider}
