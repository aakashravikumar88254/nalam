from collections.abc import AsyncIterator

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.orm import DeclarativeBase

from app.config import settings

engine = create_async_engine(settings.database_url, pool_size=10, max_overflow=20, pool_pre_ping=True)
SessionLocal = async_sessionmaker(engine, expire_on_commit=False)


class Base(DeclarativeBase):
    pass


async def get_session() -> AsyncIterator[AsyncSession]:
    async with SessionLocal() as session:
        yield session


# Columns added after the first release. create_all() only creates missing TABLES, so existing databases get the
# new columns here (idempotent; a fresh database already has them).
_ADD_COLUMNS = [
    "ALTER TABLE symptoms ADD COLUMN IF NOT EXISTS status VARCHAR(20) NOT NULL DEFAULT 'open'",
    "ALTER TABLE symptoms ADD COLUMN IF NOT EXISTS last_checked_at TIMESTAMPTZ",
    "ALTER TABLE symptoms ADD COLUMN IF NOT EXISTS resolved_at TIMESTAMPTZ",
    "ALTER TABLE symptoms ADD COLUMN IF NOT EXISTS assessment JSONB NOT NULL DEFAULT '{}'::jsonb",
    "ALTER TABLE tickets ADD COLUMN IF NOT EXISTS reply_told_at TIMESTAMPTZ",
    "ALTER TABLE conversations ADD COLUMN IF NOT EXISTS voice_notes JSONB",
    "ALTER TABLE conversations ADD COLUMN IF NOT EXISTS care_answers JSONB",
    "ALTER TABLE patients ADD COLUMN IF NOT EXISTS adaptations JSONB NOT NULL DEFAULT '{}'::jsonb",
    "ALTER TABLE doctors ADD COLUMN IF NOT EXISTS password_hash VARCHAR(200)",
    "ALTER TABLE family_contacts ADD COLUMN IF NOT EXISTS password_hash VARCHAR(200)",
    # Telugu added (4 Dec 2026): the language CHECK constraint lists the allowed codes
    "ALTER TABLE patients DROP CONSTRAINT IF EXISTS language",
    "ALTER TABLE patients ADD CONSTRAINT language CHECK (language IN ('ta', 'en', 'hi', 'te'))",
]


async def create_tables() -> None:
    from sqlalchemy import text

    from app import models  # noqa: F401  (registers tables)

    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
        for sql in _ADD_COLUMNS:
            await conn.execute(text(sql))
