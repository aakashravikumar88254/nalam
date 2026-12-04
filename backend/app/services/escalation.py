"""Raising alerts and notifying people. Level rules live here, in code, not in the prompt.

Level 1: shows in the doctor's daily report / dashboard only.
Level 2: SMS the doctor right away (and the family too when notify_family=True: a moderate / severe symptom).
Level 3: SMS the doctor, phone the first family contact, SMS the other family contacts.
         (The agent separately tells the patient to call 108.)
"""

import uuid

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import settings
from app.models import (
    Alert,
    AlertSource,
    AlertStatus,
    Doctor,
    FamilyContact,
    Notification,
    NotifyChannel,
    Patient,
    RiskLevel,
)
from app.services.notifier import notifier


async def raise_alert(
    session: AsyncSession,
    *,
    patient_id: uuid.UUID,
    level: int,
    reason: str,
    source: AlertSource,
    dedupe_key: str,
    conversation_id: uuid.UUID | None = None,
    details: dict | None = None,
    notify_family: bool = False,
) -> Alert | None:
    """Create an alert and send notifications. Returns None if an equal-or-higher open alert already exists."""
    level = max(1, min(3, int(level)))

    existing = await session.scalar(
        select(Alert)
        .where(Alert.patient_id == patient_id, Alert.dedupe_key == dedupe_key, Alert.status == AlertStatus.open)
        .order_by(Alert.level.desc())
        .limit(1)
    )
    if existing and existing.level >= level:
        return None

    patient = await session.get(Patient, patient_id)
    if patient is None:
        raise ValueError(f"unknown patient {patient_id}")

    alert = Alert(
        patient_id=patient_id,
        conversation_id=conversation_id,
        level=level,
        reason=reason,
        source=source,
        dedupe_key=dedupe_key,
        details=details or {},
    )
    session.add(alert)
    await session.flush()

    if level >= 2:
        patient.risk_level = RiskLevel.high
    elif patient.risk_level == RiskLevel.low:
        patient.risk_level = RiskLevel.medium

    await _notify(session, alert, patient, notify_family)
    return alert


async def _notify(session: AsyncSession, alert: Alert, patient: Patient, notify_family: bool = False) -> None:
    if alert.level < 2:
        return

    doctor = await session.get(Doctor, patient.doctor_id)
    link = f"{settings.public_base_url}/patients/{patient.id}"
    doctor_msg = f"[Nalam L{alert.level}] {patient.name}: {alert.reason}. {link}"
    await _send(session, alert, NotifyChannel.sms, doctor.name, doctor.phone, doctor_msg)

    if alert.level >= 3:
        family = (
            await session.scalars(
                select(FamilyContact).where(FamilyContact.patient_id == patient.id).order_by(FamilyContact.priority)
            )
        ).all()
        family_msg = (
            f"URGENT: {patient.name} may need help now ({alert.reason}). Please check on them immediately. "
            f"If serious, call {settings.emergency_number}. Dr. {doctor.name} has been informed."
        )
        for i, contact in enumerate(family):
            channel = NotifyChannel.call if i == 0 else NotifyChannel.sms
            await _send(session, alert, channel, contact.name, contact.phone, family_msg)
    elif notify_family:   # level 2: not urgent enough to phone them - an SMS so they can check on the patient today
        family = (
            await session.scalars(
                select(FamilyContact).where(FamilyContact.patient_id == patient.id).order_by(FamilyContact.priority)
            )
        ).all()
        family_msg = (f"{patient.name} told the clinic's health assistant: {alert.reason}. Please check on them today. "
                      f"Dr. {doctor.name} has been informed.")
        for contact in family:
            await _send(session, alert, NotifyChannel.sms, contact.name, contact.phone, family_msg)


async def _send(session: AsyncSession, alert: Alert, channel: NotifyChannel, name: str, phone: str, body: str) -> None:
    status = await notifier.send(channel, name, phone, body)
    session.add(
        Notification(alert_id=alert.id, channel=channel, recipient_name=name, recipient_phone=phone, body=body, status=status)
    )
