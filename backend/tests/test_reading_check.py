"""The judge's numbers are a SECOND CHECK on log_reading: save only when they agree with the LLM's numbers.

The judge is stubbed (scripts/eval_judge.py measures the real one). Needs Postgres + Redis and seed.py run once.
"""

import asyncio

import pytest

from app.agent import reading_check
from app.agent.reading_check import compare
from app.agent.tools import run_tool

BP_130_80 = {"readings": [{"kind": "bp", "values": {"systolic": 130, "diastolic": 80}, "corrected_from": None}]}


def judge_heard(ctx, verdict):
    async def done():
        return verdict
    ctx.judge_task = asyncio.get_running_loop().create_task(done())


def test_compare():
    assert compare("bp", {"systolic": 130, "diastolic": 80}, BP_130_80).status == "match"
    v = compare("bp", {"systolic": 120, "diastolic": 80}, BP_130_80)
    assert v.status == "mismatch" and v.heard == "130/80"
    assert compare("sugar", {"value": 110}, BP_130_80).status == "no_check"            # judge heard no sugar
    assert compare("bp", {"systolic": 130, "diastolic": 80}, None).status == "no_check"  # judge unavailable
    fixed = {"readings": [{"kind": "sugar", "values": {"value": 100}, "corrected_from": 120}]}
    assert compare("sugar", {"value": 100}, fixed).corrected
    assert compare("temperature", {"value": 99.1}, {"readings": [{"kind": "temperature", "values": {"value": 99.1}}]}
                   ).status == "match"


async def test_agreeing_reading_is_saved(voice_session):
    ctx = voice_session.tools
    ctx.verified = True
    judge_heard(ctx, BP_130_80)
    r = await run_tool("log_reading", {"kind": "bp", "value": 130, "value2": 80}, ctx)
    assert r["saved"]


async def test_disagreeing_reading_is_asked_again_twice_then_saved(voice_session):
    ctx = voice_session.tools
    ctx.verified = True
    judge_heard(ctx, BP_130_80)
    args = {"kind": "bp", "value": 120, "value2": 80}
    first = await run_tool("log_reading", args, ctx)
    assert not first["saved"] and "130/80" in first["instruction_for_agent"]
    assert not (await run_tool("log_reading", args, ctx))["saved"]
    assert (await run_tool("log_reading", args, ctx))["saved"]   # never loops forever: the agent's numbers win on try 3


async def test_judge_down_means_saved_as_before(voice_session):
    voice_session.tools.verified = True
    voice_session.tools.judge_task = None
    r = await run_tool("log_reading", {"kind": "sugar", "value": 140, "context": "fasting"}, voice_session.tools)
    assert r["saved"] and r["status"] == "above_target"


async def test_slow_judge_does_not_hold_the_tool(voice_session):
    ctx = voice_session.tools
    ctx.verified = True

    async def slow():
        await asyncio.sleep(5)
    ctx.judge_task = asyncio.get_running_loop().create_task(slow())
    r = await run_tool("log_reading", {"kind": "sugar", "value": 101, "context": "fasting"}, ctx)
    assert r["saved"]   # waited at most reading_check.WAIT_IN_TOOL_S
    ctx.judge_task.cancel()
    assert reading_check.WAIT_IN_TOOL_S <= 1.0


async def test_judge_seen_correction_replaces_the_earlier_reading(voice_session):
    ctx = voice_session.tools
    ctx.verified = True
    ctx.judge_task = None
    await run_tool("log_reading", {"kind": "sugar", "value": 120, "context": "fasting", "hours_ago": 0}, ctx)
    judge_heard(ctx, {"readings": [{"kind": "sugar", "values": {"value": 100}, "context": "fasting", "corrected_from": 120}]})
    r = await run_tool("log_reading", {"kind": "sugar", "value": 100, "context": "random", "hours_ago": 5}, ctx)
    assert r["saved"] and r["replaced_wrong_reading"] == "120"   # explicit correction, even with a different timing


@pytest.mark.parametrize("voice_session", [["Heart failure"]], indirect=True)
async def test_any_care_plan_reading_is_saved_with_its_limits(voice_session):
    ctx = voice_session.tools
    ctx.verified = True
    ctx.judge_task = None
    r = await run_tool("log_reading", {"kind": "pulse", "value": 44}, ctx)
    assert r["saved"] and r["alert_level"] == 2 and "pulse 44" in r["note"]
    r = await run_tool("log_reading", {"kind": "weight", "value": 71.5}, ctx)
    assert r["saved"] and r["in_range"]
    bad = await run_tool("log_reading", {"kind": "weight", "value": 900}, ctx)
    assert not bad["saved"] and "again" in bad["instruction_for_agent"]
    unknown = await run_tool("log_reading", {"kind": "cholesterol", "value": 200}, ctx)
    assert not unknown["saved"] and "weight" in unknown["error"]
