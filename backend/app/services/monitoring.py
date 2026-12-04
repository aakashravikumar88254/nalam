"""Runs the anomaly checks for a patient against their stored history and raises alerts - for every reading in their
care plan (trend, personal baseline, the plan's own 'change' rule such as weight +2 kg in 3 days) and for adherence.

Called after every conversation ends, and can be run for everyone by a daily job.
"""

import uuid
from collections import defaultdict
from datetime import date, datetime, timedelta, timezone

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models import Alert, AlertSource, DoctorRules, MedicationLog, Patient, Reading
from app.safety import anomaly
from app.services.context import load_care_plan
from app.services.escalation import raise_alert

IST = timezone(timedelta(hours=5, minutes=30))


async def run_anomaly_checks(session: AsyncSession, patient_id: uuid.UUID, conversation_id: uuid.UUID | None = None) -> list[Alert]:
    patient = await session.get(Patient, patient_id)
    rules = await session.scalar(select(DoctorRules).where(DoctorRules.doctor_id == patient.doctor_id, DoctorRules.is_active))
    plan = await load_care_plan(session, patient, rules.thresholds if rules else None)
    today = datetime.now(IST).date()
    since = datetime.now(timezone.utc) - timedelta(days=30)

    readings = (
        await session.scalars(select(Reading).where(Reading.patient_id == patient_id, Reading.measured_at >= since)
                              .order_by(Reading.measured_at))
    ).all()

    findings: list[anomaly.Finding] = []
    for d in plan.readings:
        field = d.fields[0]
        rows = [r for r in readings if r.kind == d.kind and r.values.get(field) is not None
                and (d.trend_context is None or r.context == d.trend_context)]
        if not rows:
            continue
        values = [float(r.values[field]) for r in rows]
        label = "_".join(x for x in (d.trend_context, d.kind if len(d.fields) == 1 else f"{field}_{d.kind}") if x)
        findings.append(anomaly.baseline_deviation(values[:-1], values[-1], label))
        target = d.band(field, d.trend_context).target_high
        if target is not None:
            findings.append(anomaly.rising_trend(values, target, label))
        if d.change:
            points = [(r.measured_at.astimezone(IST).date(), float(r.values.get(d.change.field, 0))) for r in rows]
            findings.append(anomaly.change_over_days(points, d.change.rise, d.change.days, label, d.unit, d.change.level))

    if plan.readings:
        last_date: date | None = readings[-1].measured_at.astimezone(IST).date() if readings else None
        findings.append(anomaly.no_recent_readings(last_date, today))

    logs = (
        await session.scalars(
            select(MedicationLog).where(MedicationLog.patient_id == patient_id, MedicationLog.log_date >= today - timedelta(days=14))
        )
    ).all()
    missed_by_day: dict[date, bool] = defaultdict(bool)
    for entry in logs:
        missed_by_day[entry.log_date] |= not entry.taken
    # A day with no logs at all is unknown, not "missed", so only days with entries count.
    findings.append(anomaly.missed_doses({d: m for d, m in missed_by_day.items()}, today))

    alerts = []
    for f in filter(None, findings):
        alert = await raise_alert(
            session,
            patient_id=patient_id,
            level=f.level,
            reason=f.reason,
            source=AlertSource.anomaly,
            dedupe_key=f"anomaly:{f.key}",
            conversation_id=conversation_id,
            details=f.details,
        )
        if alert:
            alerts.append(alert)
    return alerts
