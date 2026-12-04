"""Doctor login for the dashboard. Standard library only: scrypt password hashes, an HMAC-signed session token in an
HttpOnly cookie (8 hours). Every dashboard route needs a logged-in doctor and only shows that doctor's patients.

SESSION_SECRET (.env) signs the tokens; without it a random secret is made per process (everyone is logged out on
restart). Demo doctors get their password from DEMO_DOCTOR_PASSWORD when seed.py runs.
"""

import base64
import hashlib
import hmac
import json
import secrets
import time
import uuid

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import settings
from app.db import get_session
from app.models import AuditLog, Doctor

router = APIRouter(prefix="/api/auth", tags=["auth"])
COOKIE = "nalam_session"
SESSION_SECONDS = 8 * 3600
_SECRET = (settings.session_secret or secrets.token_hex(32)).encode()
_failures: dict[str, list[float]] = {}   # phone -> recent failed logins (slow down guessing)


def hash_password(password: str, salt: bytes | None = None) -> str:
    salt = salt or secrets.token_bytes(16)
    digest = hashlib.scrypt(password.encode(), salt=salt, n=2**14, r=8, p=1)
    return f"scrypt${salt.hex()}${digest.hex()}"


def check_password(password: str, stored: str | None) -> bool:
    if not stored or not stored.startswith("scrypt$"):
        return False
    _, salt, _digest = stored.split("$")
    return hmac.compare_digest(hash_password(password, bytes.fromhex(salt)), stored)


_DUMMY_HASH = hash_password(secrets.token_hex(16))


def make_token(subject_id: uuid.UUID, now: float | None = None, role: str = "doctor") -> str:
    """A signed session token for a doctor or (role="family") a family member - one role's token never works as the
    other's."""
    body = base64.urlsafe_b64encode(json.dumps({"d": str(subject_id), "r": role,
                                                "e": int((time.time() if now is None else now) + SESSION_SECONDS)})
                                    .encode()).decode()
    sig = hmac.new(_SECRET, body.encode(), hashlib.sha256).hexdigest()
    return f"{body}.{sig}"


def read_token(token: str | None, role: str = "doctor") -> uuid.UUID | None:
    if not token or "." not in token:
        return None
    body, sig = token.rsplit(".", 1)
    if not hmac.compare_digest(sig, hmac.new(_SECRET, body.encode(), hashlib.sha256).hexdigest()):
        return None
    try:
        data = json.loads(base64.urlsafe_b64decode(body.encode()))
        if data.get("r", "doctor") != role:
            return None
        return uuid.UUID(data["d"]) if data["e"] > time.time() else None
    except (ValueError, KeyError):
        return None


async def current_doctor(request: Request, s: AsyncSession = Depends(get_session)) -> Doctor:
    token = request.cookies.get(COOKIE)
    auth = request.headers.get("authorization", "")
    if not token and auth.lower().startswith("bearer "):
        token = auth[7:]
    doctor_id = read_token(token)
    doctor = await s.get(Doctor, doctor_id) if doctor_id else None
    if doctor is None:
        raise HTTPException(401, "Please log in")
    return doctor


class LoginIn(BaseModel):
    phone: str
    password: str


def slow_down_guessing(key: str) -> list[float]:
    """Recent failed logins for this phone; 429 after 5 in 5 minutes. Pass the list to failed_login() on a failure."""
    now = time.time()
    for k in [k for k, ts in _failures.items() if now - ts[-1] >= 300]:   # forget old failures, or the dict only grows
        del _failures[k]
    recent = [t for t in _failures.get(key, []) if now - t < 300]
    if len(recent) >= 5:
        raise HTTPException(429, "Too many attempts - try again in a few minutes")
    return recent


def failed_login(key: str, recent: list[float]) -> HTTPException:
    _failures[key] = recent + [time.time()]
    return HTTPException(401, "Phone number or password is wrong")


@router.post("/login")
async def login(body: LoginIn, response: Response, s: AsyncSession = Depends(get_session)):
    phone = body.phone.replace(" ", "")
    recent = slow_down_guessing(f"doctor:{phone}")
    doctor = await s.scalar(select(Doctor).where(Doctor.phone == phone))
    # an unknown phone is hashed too, so the answer time doesn't show which phones are doctors
    if not check_password(body.password, doctor.password_hash if doctor else _DUMMY_HASH) or doctor is None:
        raise failed_login(f"doctor:{phone}", recent)
    _failures.pop(f"doctor:{phone}", None)
    s.add(AuditLog(actor=f"doctor:{doctor.id}", action="login", entity="doctor", entity_id=str(doctor.id)))
    await s.commit()
    token = make_token(doctor.id)
    response.set_cookie(COOKIE, token, max_age=SESSION_SECONDS, httponly=True, samesite="strict",
                        secure=settings.cookie_secure)
    return {"doctor": {"id": doctor.id, "name": doctor.name, "specialty": doctor.specialty}}


@router.post("/logout")
async def logout(response: Response):
    response.delete_cookie(COOKIE)
    return {"ok": True}


@router.get("/me")
async def me(doctor: Doctor = Depends(current_doctor)):
    return {"id": doctor.id, "name": doctor.name, "specialty": doctor.specialty}
