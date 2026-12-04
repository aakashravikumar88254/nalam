"""Which doses a call asks about (voice/session.py dose_slots_to_ask). No network, no database."""

import uuid
from datetime import datetime

from app.voice import session as sess

RX = {"prescriptions": [{"drug": "Metformin", "when": ["morning", "night"]}]}


def _at(monkeypatch, hour):
    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return datetime(2026, 12, 2, hour, 0, tzinfo=tz)
    from app.agent import tools
    monkeypatch.setattr(tools, "datetime", Clock)
    monkeypatch.delenv("NALAM_EVAL_CLOCK", raising=False)
    return sess.VoiceSession(uuid.uuid4(), "Test", "ta", "outbound", RX, tools=None)


def test_not_due_dose_is_not_asked(monkeypatch):
    # 1 AM: this morning's tablet can't be taken yet (log_medication would refuse it) - only last night's
    assert _at(monkeypatch, 1).dose_slots_to_ask() == [("night", "yesterday")]


def test_morning_call_asks_last_night_and_this_morning(monkeypatch):
    assert _at(monkeypatch, 9).dose_slots_to_ask() == [("night", "yesterday"), ("morning", "today")]


def test_eval_clock(monkeypatch):
    _at(monkeypatch, 1)
    monkeypatch.setenv("NALAM_EVAL_CLOCK", "09:30")
    from app.agent.tools import now_ist
    assert (now_ist().hour, now_ist().minute) == (9, 30)
