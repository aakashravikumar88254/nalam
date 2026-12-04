"""Voice: a reading is saved only after the bot read it back (agent/tools.py read_back / log_reading).
Eval run: the patient said one number, the judge heard none, and the LLM saved BP 112/72 - a made-up 72."""

import pytest

from app.agent.tools import read_back, run_tool

pytestmark = pytest.mark.readback


def test_read_back_needs_every_number_in_the_bots_last_line():
    lines = [("bot", "மேல 130, கீழ 80, சரியா?"), ("patient", "ஆமா")]
    assert read_back({"systolic": 130, "diastolic": 80}, lines)
    assert not read_back({"systolic": 112, "diastolic": 72}, [("bot", "இன்னைக்கு சுகர் எவ்ளோ?"), ("patient", "112")])
    assert read_back({"value": 64.4}, [("bot", "64.4 kg, right?")])
    assert read_back({"value": 112}, [("bot", "112.0, சரியா?")])
    assert not read_back({"value": 112}, [])


async def test_unconfirmed_reading_is_not_saved_until_read_back(voice_session):
    t = voice_session.tools
    t.verified = True
    t.recent_lines += [("bot", "இன்னைக்கு சுகர் செக் பண்ணீங்களா?"), ("patient", "நூத்தி பன்னெண்டு")]
    r = await run_tool("log_reading", {"kind": "bp", "value": 112, "value2": 72}, t)
    assert not r["saved"] and "read it back" in r["instruction_for_agent"]     # the made-up 72 is not saved
    t.recent_lines += [("bot", "சுகர் 112, சரியா?"), ("patient", "ஆமா")]
    r = await run_tool("log_reading", {"kind": "sugar", "value": 112, "context": "fasting"}, t)
    assert r["saved"]
