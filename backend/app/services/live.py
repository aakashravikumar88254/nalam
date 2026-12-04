"""Live updates for the doctor dashboard and the family page: a change marker the page polls (it re-renders when the
marker changes) and the calls happening right now. The voice bot runs in another process and writes to Postgres, so
the database itself is what changes - nothing has to be told."""

from datetime import datetime, timedelta, timezone

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models import (
    Alert,
    CareNote,
    Conversation,
    ConversationStatus,
    MedicationLog,
    Message,
    Patient,
    Reading,
    Symptom,
    Ticket,
)

LIVE_GAP = timedelta(minutes=3)   # a call with no new words for this long is not shown as live (the bot may have crashed)


async def changes(s: AsyncSession, patient_ids, *, with_lines: bool = True) -> dict:
    """patient_ids: a select of the patient ids this viewer may see. with_lines=False: no transcript lines (family)."""
    marks = [
        select(func.max(Message.created_at)).join(Conversation).where(Conversation.patient_id.in_(patient_ids)),
        select(func.max(Conversation.started_at)).where(Conversation.patient_id.in_(patient_ids)),
        select(func.max(Conversation.ended_at)).where(Conversation.patient_id.in_(patient_ids)),
        select(func.count(Conversation.summary)).where(Conversation.patient_id.in_(patient_ids)),   # summary written
        select(func.max(Reading.created_at)).where(Reading.patient_id.in_(patient_ids)),
        select(func.max(MedicationLog.created_at)).where(MedicationLog.patient_id.in_(patient_ids)),
        select(func.max(Symptom.reported_at)).where(Symptom.patient_id.in_(patient_ids)),
        select(func.max(Symptom.last_checked_at)).where(Symptom.patient_id.in_(patient_ids)),
        select(func.max(Alert.created_at)).where(Alert.patient_id.in_(patient_ids)),
        select(func.max(Alert.acknowledged_at)).where(Alert.patient_id.in_(patient_ids)),
        select(func.max(Ticket.created_at)).where(Ticket.patient_id.in_(patient_ids)),
        select(func.max(Ticket.answered_at)).where(Ticket.patient_id.in_(patient_ids)),
        select(func.max(CareNote.created_at)).where(CareNote.patient_id.in_(patient_ids)),
    ]
    values = (await s.execute(select(*[m.scalar_subquery() for m in marks]))).one()
    version = "|".join("" if v is None else v.isoformat() if isinstance(v, datetime) else str(v) for v in values)

    now = datetime.now(timezone.utc)
    last_word = (select(Message.conversation_id, func.max(Message.created_at).label("at"))
                 .group_by(Message.conversation_id).subquery())
    rows = (await s.execute(
        select(Conversation, Patient.name, last_word.c.at)
        .join(Patient, Patient.id == Conversation.patient_id)
        .outerjoin(last_word, last_word.c.conversation_id == Conversation.id)
        .where(Conversation.patient_id.in_(patient_ids), Conversation.status == ConversationStatus.in_progress,
               func.coalesce(last_word.c.at, Conversation.started_at) > now - LIVE_GAP)
        .order_by(Conversation.started_at))).all()
    calls = []
    for conv, name, _ in rows:
        call = {"conversation_id": conv.id, "patient_id": conv.patient_id, "patient_name": name,
                "started_at": conv.started_at, "channel": conv.channel.value}
        if with_lines:
            last = await s.scalar(select(Message).where(Message.conversation_id == conv.id)
                                  .order_by(Message.created_at.desc()).limit(1))
            call["last_line"] = {"role": last.role.value, "text": last.text} if last else None
        calls.append(call)
    return {"v": version, "calls": calls}
