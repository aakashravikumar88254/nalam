"""Exotel phone calls: start an outbound check-in call, and tell the bot which patient a call is for.

Outbound:  start_call() -> Exotel dials the number -> the call flow's Voicebot applet opens a WebSocket to our bot
           (wss://<tunnel>/ws). The Exotel call id is stored in Redis with the patient, so the bot knows who it called.
Inbound:   the patient calls the ExoPhone -> same Voicebot applet -> the bot looks the caller up by phone number.
"""

import hmac
import json
from urllib.parse import parse_qs

import httpx

from app.config import settings
from app.services.context import redis_client
from app.voice.session import normalise_phone

_KEY = "nalam:exotel_call:{}"


def _check_config():
    missing = [k for k in ("exotel_account_sid", "exotel_api_key", "exotel_api_token", "exotel_caller_id", "exotel_app_id")
               if not getattr(settings, k)]
    if missing:
        raise RuntimeError(f"Missing in .env: {', '.join(m.upper() for m in missing)}")


async def start_call(dial_number: str, patient_phone: str, direction: str = "outbound") -> str:
    """Ask Exotel to call `dial_number` and connect it to the voice bot as a check-in for the patient `patient_phone`.
    direction="inbound" runs the HOTLINE conversation ("how can I help?") on a call the bot places - for testing the
    hotline when the ExoPhone can't take incoming calls (e.g. on a trial account). Returns the Exotel call id."""
    _check_config()
    sid = settings.exotel_account_sid
    url = f"https://{settings.exotel_subdomain}/v1/Accounts/{sid}/Calls/connect.json"
    data = {
        "From": dial_number,
        "CallerId": settings.exotel_caller_id,
        "Url": f"http://my.exotel.com/{sid}/exoml/start_voice/{settings.exotel_app_id}",
        "CallType": "trans",
        "TimeLimit": "600",          # hard stop after 10 minutes (credits)
        "TimeOut": "30",             # ring for 30 s
    }
    async with httpx.AsyncClient(timeout=20) as client:
        r = await client.post(url, data=data, auth=(settings.exotel_api_key, settings.exotel_api_token))
    if r.status_code >= 300:
        raise RuntimeError(f"Exotel refused the call ({r.status_code}): {r.text[:300]}")
    call_sid = r.json()["Call"]["Sid"]
    await redis_client().set(_KEY.format(call_sid), json.dumps(
        {"patient_phone": normalise_phone(patient_phone), "direction": direction}), ex=3600)
    return call_sid


async def who_is_on_the_call(call_id: str | None, from_number: str | None, to_number: str | None) -> tuple[str, str]:
    """(patient phone, direction) for an Exotel call."""
    if call_id:
        try:
            saved = await redis_client().get(_KEY.format(call_id))
        except Exception:
            saved = None
        if saved:
            d = json.loads(saved)
            return d["patient_phone"], d["direction"]
    caller = normalise_phone(from_number or "")
    demo = normalise_phone(settings.demo_caller_phone) if settings.demo_caller_phone else None
    if demo and demo in {caller, normalise_phone(to_number or "")}:
        return settings.voice_test_patient_phone, "inbound" if caller == demo else "outbound"
    return caller, "inbound"


def _params(custom) -> dict:
    if isinstance(custom, dict):
        return custom
    if isinstance(custom, str) and custom:
        try:
            return json.loads(custom)
        except ValueError:
            return {k: v[0] for k, v in parse_qs(custom.lstrip("?")).items()}
    return {}


def is_our_call(account_sid: str | None, custom_parameters) -> tuple[bool, str]:
    """Reject WebSocket connections that are not real calls from our Exotel account (the tunnel URL is public)."""
    if not settings.exotel_account_sid or account_sid != settings.exotel_account_sid:
        return False, "not from our Exotel account"
    if settings.exotel_ws_key:
        key = str(_params(custom_parameters).get("key", ""))
        if not hmac.compare_digest(key, settings.exotel_ws_key):
            return False, "missing or wrong key"
    return True, ""
