"""Shared test setup.

Tests run against their OWN database (nalam_test, on the same Postgres server) and Redis index, created and seeded
once per run - they never touch the demo data (before this, every run left test patients, calls and thousands of
simulated SMS rows in it)."""

import uuid
from urllib.parse import urlsplit, urlunsplit

import pytest

from app.config import settings

TEST_DB = "nalam_test"
_main_db = settings.database_url
# before anything imports app.db (its engine is made from this URL at import time)
settings.database_url = urlunsplit(urlsplit(_main_db)._replace(path="/" + TEST_DB))
settings.redis_url = urlunsplit(urlsplit(settings.redis_url)._replace(path="/1"))

from app.agent import judge  # noqa: E402


@pytest.fixture(scope="session", autouse=True)
async def _test_database():
    """Create the test database if needed, then the tables and the fictional seed data (only what is missing)."""
    import asyncpg

    def plain(url: str) -> str:   # asyncpg wants postgresql://, SQLAlchemy has postgresql+asyncpg://
        return urlunsplit(urlsplit(url)._replace(scheme="postgresql"))
    try:
        conn = await asyncpg.connect(plain(_main_db))
    except Exception as e:  # pragma: no cover
        pytest.skip(f"database not available: {e}", allow_module_level=True)
    try:
        if not await conn.fetchval("SELECT 1 FROM pg_database WHERE datname = $1", TEST_DB):
            await conn.execute(f'CREATE DATABASE "{TEST_DB}"')
    finally:
        await conn.close()
    import seed
    await seed.seed(reset=False)
    yield


@pytest.fixture
async def voice_session(request):
    """A throwaway patient on a voice call; conditions via indirect parametrize (default: Type 2 diabetes)."""
    from sqlalchemy import delete, select

    from app.db import SessionLocal
    from app.models import AuditLog, Doctor, Patient
    from app.voice.session import end_voice_session, start_voice_session

    phone = f"+9198{uuid.uuid4().int % 10**8:08d}"
    async with SessionLocal() as s:
        doctor = await s.scalar(select(Doctor).limit(1))
        p = Patient(doctor_id=doctor.id, name="Test Voice Patient", phone=phone, year_of_birth=1950, language="ta",
                    conditions=getattr(request, "param", ["Type 2 diabetes"]))
        s.add(p)
        await s.commit()
    session = await start_voice_session(phone)
    yield session
    await end_voice_session(session)
    async with SessionLocal() as s:
        await s.execute(delete(AuditLog).where(AuditLog.entity_id == str(p.id)))
        await s.delete(await s.get(Patient, p.id))
        await s.commit()


@pytest.fixture(autouse=True)
def _no_network_judge(monkeypatch):
    """Unit tests check the code paths, so the judge never calls a real model here (its accuracy is measured with
    scripts/eval_judge.py). By default it behaves as if it were down; tests that need a verdict use `judge_says`."""
    async def down(kind, system, user):
        return None
    monkeypatch.setattr(judge, "_ask", down)
    monkeypatch.setattr(judge, "enabled", lambda: True)


@pytest.fixture
def judge_says(monkeypatch):
    """judge_says(patient={...}, reply={...}): the raw JSON the judge model returns for each kind of check."""
    def set_(patient: dict | None = None, reply: dict | None = None, delay: float = 0.0):
        import asyncio

        async def fake(kind, system, user):
            if delay:
                await asyncio.sleep(delay)
            return patient if kind == "patient" else reply
        monkeypatch.setattr(judge, "_ask", fake)
    return set_


@pytest.fixture(autouse=True)
def _readings_read_back(request, monkeypatch):
    """Most tests are about what happens to a reading once it is saved, so the 'read it back first' rule
    (tools.read_back) passes by default. Tests of that rule are marked @pytest.mark.readback and get the real one."""
    if "readback" not in request.keywords:
        from app.agent import tools
        monkeypatch.setattr(tools, "read_back", lambda values, lines: True)
