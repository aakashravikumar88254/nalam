"""Everything the agent needs to know about a patient, loaded once and cached in Redis.

During a live call every tool round-trip to Postgres adds latency, so the context is read from
Redis (sub-millisecond) and invalidated whenever we write a new reading for that patient.
"""

import json
import logging
import uuid
from datetime import datetime, timedelta, timezone

import redis.asyncio as aioredis
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app import care_plans
from app.config import settings
from app.models import (
    CareNote,
    CarePlan,
    Conversation,
    ConversationStatus,
    Doctor,
    DoctorRules,
    MedicationLog,
    Patient,
    Prescription,
    Symptom,
    SymptomStatus,
    Ticket,
    Reading,
    TicketStatus,
)

log = logging.getLogger("context")
IST = timezone(timedelta(hours=5, minutes=30))

_redis: aioredis.Redis | None = None


def redis_client() -> aioredis.Redis:
    global _redis
    if _redis is None:
        _redis = aioredis.from_url(settings.redis_url, decode_responses=True)
    return _redis


def _key(patient_id: uuid.UUID) -> str:
    return f"ctx:{patient_id}"


def _ist(dt: datetime) -> str:
    return dt.astimezone(IST).strftime("%d %b %Y, %I:%M %p")


def _voice_summary(c: Conversation) -> dict:
    signs = sorted({s for n in c.voice_notes or [] for s in n.get("signs") or []})
    heard = "; ".join(n["heard"] for n in c.voice_notes or [] if n.get("heard"))[:200]
    style = "; ".join(n["talk_style"] for n in c.voice_notes or [] if n.get("talk_style"))[:200]
    return {"date": _ist(c.started_at), "signs": signs, "heard": heard, "talk_style": style}


def _reading_text(r: Reading, plan: care_plans.Plan) -> str:
    d = plan.reading(r.kind)
    if d is None:
        return f"{r.kind} {r.values} {r.unit}".strip()
    return d.text(r.values, r.context)


USUAL_WINDOW_DAYS = 30
USUAL_AFTER_CALLS = 3


def usual_signs(plan: care_plans.Plan, symptoms: list[Symptom]) -> list[str]:
    """Warning signs (level 1-2 in the care plan) reported on USUAL_AFTER_CALLS+ different calls in the last 30 days,
    each time checked and never severe, worse or with a red flag. Level-3 signs are never 'usual'."""
    calls: dict[str, set] = {}
    for sym in symptoms:
        sign = plan.sign(sym.category or "")
        if sign is None or sign.level >= care_plans.RED_FLAG_LEVEL or sym.conversation_id is None:
            continue
        answers = (sym.assessment or {}).get("answers") or {}
        if (sym.assessment or {}).get("level", 0) >= 3 or answers.get("how_bad") == "severe" \
                or answers.get("trend") == "worse" or answers.get("red_flags_present"):
            calls[sign.id] = {None}   # once serious, never "usual"
            continue
        if None not in calls.get(sign.id, set()):
            calls.setdefault(sign.id, set()).add(sym.conversation_id)
    return sorted(k for k, v in calls.items() if None not in v and len(v) >= USUAL_AFTER_CALLS)


async def load_care_plan(session: AsyncSession, patient: Patient, doctor_thresholds: dict | None) -> care_plans.Plan:
    stored = await session.scalar(select(CarePlan).where(CarePlan.patient_id == patient.id, CarePlan.is_active))
    return care_plans.resolve(stored.plan if stored else None, patient.conditions, doctor_thresholds)


async def load_patient_context(session: AsyncSession, patient_id: uuid.UUID) -> dict:
    patient = await session.get(Patient, patient_id)
    if patient is None:
        raise ValueError(f"unknown patient {patient_id}")
    doctor = await session.get(Doctor, patient.doctor_id)
    rules = await session.scalar(
        select(DoctorRules).where(DoctorRules.doctor_id == doctor.id, DoctorRules.is_active)
    )
    since = datetime.now(timezone.utc) - timedelta(days=7)

    prescriptions = (
        await session.scalars(
            select(Prescription).where(Prescription.patient_id == patient_id, Prescription.is_active).order_by(Prescription.drug)
        )
    ).all()
    plan = await load_care_plan(session, patient, rules.thresholds if rules else None)
    readings = (
        await session.scalars(
            select(Reading).where(Reading.patient_id == patient_id, Reading.measured_at >= since)
            .order_by(Reading.measured_at.desc())
        )
    ).all()
    symptoms = (
        await session.scalars(
            select(Symptom).where(Symptom.patient_id == patient_id, Symptom.reported_at >= since).order_by(Symptom.reported_at.desc())
        )
    ).all()
    tickets = (
        await session.scalars(
            select(Ticket)
            .where(Ticket.patient_id == patient_id, Ticket.created_at >= datetime.now(timezone.utc) - timedelta(days=30))
            .order_by(Ticket.created_at.desc())
            .limit(10)
        )
    ).all()

    # Memory, like a nurse who knows the patient: what is still open from earlier calls, and who the person is.
    open_symptoms = (
        await session.scalars(
            select(Symptom).where(Symptom.patient_id == patient_id, Symptom.status != SymptomStatus.gone,
                                  Symptom.reported_at >= datetime.now(timezone.utc) - timedelta(days=14))
            .order_by(Symptom.reported_at.desc()).limit(4)
        )
    ).all()
    care_notes = (
        await session.scalars(
            select(CareNote).where(CareNote.patient_id == patient_id, CareNote.is_active)
            .order_by(CareNote.created_at.desc()).limit(8)
        )
    ).all()
    today = datetime.now(IST).date()
    missed = (
        await session.execute(
            select(MedicationLog, Prescription.drug).join(Prescription, Prescription.id == MedicationLog.prescription_id)
            .where(MedicationLog.patient_id == patient_id, MedicationLog.taken.is_(False),
                   MedicationLog.log_date >= today - timedelta(days=2), MedicationLog.log_date < today)
        )
    ).all()
    last_call = await session.scalar(
        select(Conversation).where(Conversation.patient_id == patient_id, Conversation.status == ConversationStatus.completed,
                                   Conversation.summary.is_not(None))
        .order_by(Conversation.started_at.desc()).limit(1)
    )
    history = (
        await session.scalars(
            select(Symptom).where(Symptom.patient_id == patient_id, Symptom.category.is_not(None),
                                  Symptom.reported_at >= datetime.now(timezone.utc) - timedelta(days=USUAL_WINDOW_DAYS))
        )
    ).all()
    answered = await session.scalar(
        select(Conversation).where(Conversation.patient_id == patient_id, Conversation.care_answers.is_not(None))
        .order_by(Conversation.started_at.desc()).limit(1)
    )
    voiced = (
        await session.scalars(
            select(Conversation).where(Conversation.patient_id == patient_id, Conversation.voice_notes.is_not(None))
            .order_by(Conversation.started_at.desc()).limit(5)
        )
    ).all()
    now = datetime.now(IST)
    return {
        "patient": {
            "id": str(patient.id),
            "name": patient.name,
            "age": now.year - patient.year_of_birth,  # year of birth itself is NOT given to the LLM (identity secret)
            "gender": patient.gender,
            "preferred_language": patient.language.value,
            "conditions": patient.conditions,
        },
        # how the bot adapts to this person (voice/adapt.py)
        "adaptations": patient.adaptations or {},
        # care-plan warning signs that are usual for them (reported on several calls, never serious): checked as
        # always, but not an alert to the doctor every time
        "usual_signs": usual_signs(plan, history) if plan.learn_usual else [],
        "doctor": {"name": doctor.name, "specialty": doctor.specialty},
        "care_plan": plan.model_dump(mode="json"),
        "doctor_rules": {
            "instructions": rules.instructions if rules else "",
            "phrasing": rules.phrasing if rules else {},
        },
        "prescriptions": [
            {
                "drug": p.drug,
                "dose": p.dose,
                "when": p.slots,
                "food": p.food_relation.value.replace("_", " "),
                "tablet_looks_like": p.tablet_description,
                "purpose": p.purpose,
                "instructions": p.instructions,
            }
            for p in prescriptions
        ],
        "last_7_days_readings": [
            {"kind": r.kind, "reading": _reading_text(r, plan), "status": r.status.value, "measured_at": _ist(r.measured_at)}
            for r in readings
        ],
        "last_7_days_symptoms": [
            {"symptom": s.description, "severity": s.severity.value, "reported_at": _ist(s.reported_at)} for s in symptoms
        ],
        "doctor_replies": [
            {"question": t.question, "doctor_reply": t.doctor_reply} for t in tickets if t.status == TicketStatus.answered and t.doctor_reply
        ],
        "questions_waiting_for_doctor": [t.question for t in tickets if t.status == TicketStatus.open],
        "doctor_replies_not_told": [
            {"id": str(t.id), "question": t.question, "doctor_reply": t.doctor_reply}
            for t in tickets if t.status == TicketStatus.answered and t.doctor_reply and t.reply_told_at is None
        ],
        "open_symptoms": [
            {"id": str(s.id), "symptom": s.description[:160], "category": s.category, "status": s.status.value,
             "reported_at": _ist(s.reported_at),
             "last_check": (s.assessment or {}).get("reason")}
            for s in open_symptoms
        ],
        "missed_doses_recent": [f"{drug} {log.slot.value} on {log.log_date.strftime('%d %b')}" for log, drug in missed],
        "care_notes": [n.note for n in care_notes if n.source != "doctor"],
        # notes the doctor typed for this patient ("he shouldn't eat dosa"): instructions that come before the clinic guide
        "doctor_notes": [n.note for n in care_notes if n.source == "doctor"],
        # answers to the doctor's care-plan questions on the last call that had them ("usual: 2 pillows")
        "last_care_answers": {a["id"]: a["answer"] for a in (answered.care_answers if answered else [])},
        "last_call": ({"date": _ist(last_call.started_at), "summary": last_call.summary[:400]} if last_call else None),
        # how they sounded on recent calls (speech-to-speech bot), newest first: lets the bot compare with their usual voice
        "voice_history": [_voice_summary(c) for c in voiced],
        "now": now.strftime("%A %d %b %Y, %I:%M %p IST"),
    }


async def get_patient_context(session: AsyncSession, patient_id: uuid.UUID) -> dict:
    try:
        cached = await redis_client().get(_key(patient_id))
        if cached:
            return json.loads(cached)
    except Exception as e:  # Redis down must never break a call
        log.warning("redis get failed: %s", e)

    ctx = await load_patient_context(session, patient_id)
    try:
        await redis_client().set(_key(patient_id), json.dumps(ctx), ex=settings.context_cache_seconds)
    except Exception as e:
        log.warning("redis set failed: %s", e)
    return ctx


async def invalidate_context(patient_id: uuid.UUID) -> None:
    try:
        await redis_client().delete(_key(patient_id))
    except Exception as e:
        log.warning("redis delete failed: %s", e)
