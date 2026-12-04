import logging
from contextlib import asynccontextmanager

from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware

from app.api import auth, chat, dashboard, family
from app.config import settings
from app.db import create_tables

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")


@asynccontextmanager
async def lifespan(app: FastAPI):
    await create_tables()
    yield


app = FastAPI(title="Nalam - Voice-first patient care agent", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://127.0.0.1:3000"],
    allow_methods=["*"],
    allow_headers=["*"],
)
app.include_router(auth.router)
app.include_router(chat.router)
app.include_router(dashboard.router)
app.include_router(family.router)

# The doctor dashboard (app/web): a single-page app, no build step. http://localhost:8000/
WEB = Path(__file__).parent / "web"
app.mount("/static", StaticFiles(directory=WEB), name="static")


@app.get("/", include_in_schema=False)
async def dashboard_page():
    return FileResponse(WEB / "index.html")


@app.get("/family", include_in_schema=False)
async def family_page():
    """The family page: a son or daughter follows their parent's health. http://localhost:8000/family"""
    return FileResponse(WEB / "family.html")


@app.get("/patients/{patient_id}", include_in_schema=False)
async def patient_link(patient_id: str):
    """The link in alert SMS messages opens that patient in the dashboard."""
    from fastapi.responses import RedirectResponse
    return RedirectResponse(f"/#/patients/{patient_id}")


@app.get("/health")
async def health():
    return {
        "ok": True,
        "llm": {"groq": bool(settings.groq_api_key), "gemini": bool(settings.gemini_api_key)},
        "voice": {"gemini_live": bool(settings.gemini_api_key)},
    }
