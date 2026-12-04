"""A patient corrects a reading ("no, not 190 - 110"): the wrong one is removed and the emergency it caused is undone.

Needs Postgres + Redis (docker compose up -d) and seed.py run once. No LLM or speech credits used.
"""

from sqlalchemy import select

from app.agent.tools import run_tool
from app.db import SessionLocal
from app.models import Alert, AlertStatus, Reading


async def test_correction_replaces_wrong_reading_and_resolves_its_alerts(voice_session):
    ctx = voice_session.tools
    ctx.verified = True

    wrong = await run_tool("log_reading", {"kind": "bp", "value": 190, "value2": 120}, ctx)
    assert wrong["alert_level"] == 3 and ctx.emergency                       # critical -> emergency in code
    await run_tool("escalate", {"level": 3, "reason": "BP 190/120 confirmed"}, ctx)  # what the LLM did in the live test

    fixed = await run_tool("log_reading", {"kind": "bp", "value": 110, "value2": 90, "corrects_previous": True}, ctx)
    assert fixed["saved"] and fixed["replaced_wrong_reading"] == "190/120"
    assert not ctx.emergency                                                 # the emergency came only from the wrong number

    async with SessionLocal() as s:
        readings = (await s.scalars(select(Reading).where(Reading.conversation_id == ctx.conversation_id))).all()
        alerts = (await s.scalars(select(Alert).where(Alert.conversation_id == ctx.conversation_id))).all()
    assert [r.values for r in readings] == [{"systolic": 110, "diastolic": 90}]
    assert alerts and all(a.status == AlertStatus.resolved for a in alerts)   # both the threshold and the LLM's alert


async def test_correction_without_earlier_reading_just_saves(voice_session):
    voice_session.tools.verified = True
    r = await run_tool("log_reading", {"kind": "sugar", "value": 110, "context": "fasting",
                                       "corrects_previous": True}, voice_session.tools)
    assert r["saved"] and "replaced_wrong_reading" not in r
