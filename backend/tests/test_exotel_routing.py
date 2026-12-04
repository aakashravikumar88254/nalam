"""Which patient an Exotel call belongs to. Needs Redis (docker compose up -d). No calls are made."""

import json

from app.config import settings
from app.services.context import redis_client
from app.telephony.exotel import who_is_on_the_call


async def test_outbound_call_found_by_call_id():
    await redis_client().set("nalam:exotel_call:test-sid", json.dumps({"patient_phone": "+919000000102", "direction": "outbound"}), ex=60)
    assert await who_is_on_the_call("test-sid", "09999999999", "08000000000") == ("+919000000102", "outbound")


async def test_demo_phone_maps_to_test_patient(monkeypatch):
    monkeypatch.setattr(settings, "demo_caller_phone", "+91 98765 43210")
    assert await who_is_on_the_call(None, "09876543210", "08000000000") == (settings.voice_test_patient_phone, "inbound")
    assert await who_is_on_the_call("unknown", "08000000000", "9876543210") == (settings.voice_test_patient_phone, "outbound")


async def test_unknown_caller_is_looked_up_by_number(monkeypatch):
    monkeypatch.setattr(settings, "demo_caller_phone", "")
    assert await who_is_on_the_call(None, "09000000101", "08000000000") == ("+919000000101", "inbound")


def test_only_our_exotel_account_with_key(monkeypatch):
    from app.telephony.exotel import is_our_call
    monkeypatch.setattr(settings, "exotel_account_sid", "ours")
    monkeypatch.setattr(settings, "exotel_ws_key", "s3cret")
    assert is_our_call("ours", {"key": "s3cret"})[0]
    assert is_our_call("ours", "key=s3cret")[0]
    assert not is_our_call("someone-else", {"key": "s3cret"})[0]
    assert not is_our_call("ours", {})[0]
    assert not is_our_call(None, None)[0]


def test_normalise_phone():
    from app.voice.session import normalise_phone
    assert normalise_phone("09000000101") == normalise_phone("+91 90000 00101") == "+919000000101"
