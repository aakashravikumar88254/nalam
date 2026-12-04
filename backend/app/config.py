import os
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parents[2]  # Voice-Patient-Agent/


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=ROOT / ".env", extra="ignore")

    database_url: str = "postgresql+asyncpg://care:care@localhost:5434/care"
    redis_url: str = "redis://localhost:6381/0"

    groq_api_key: str = ""
    groq_model: str = "qwen/qwen3.8-27b"
    groq_reasoning_effort: str = "none"  # qwen3: "none" disables hidden thinking (fast). Use "" for models without it.
    groq_base_url: str = "https://api.groq.com/openai/v1"

    gemini_api_key: str = ""
    gemini_model: str = "gemini-3.5-flash"
    gemini_reasoning_effort: str = ""
    gemini_base_url: str = "https://generativelanguage.googleapis.com/v1beta/openai/"
    # Doctor dashboard Ask AI only (services/doctor_assistant.py): NVIDIA Nemotron, 1M context, fast MoE
    nvidia_api_key: str = ""
    nvidia_model: str = "nvidia/nemotron-3.5-lightning-30b-a3b"
    nvidia_base_url: str = "https://integrate.api.nvidia.com/v1"
    # Thinking off: ~3 s and clean answers. With a budget (1024 ~10 s, 4096 40+ s) Nemotron, cut off mid-thought, went on
    # thinking inside the answer the doctor sees. The brief already has the numbers counted in code.
    nvidia_reasoning_budget: int = 0
    # The safety judge (agent/judge.py): checks every patient turn and every reply. "groq" or "gemini".
    # Measured Nov 2026: Groq qwen3.8-27b 0.2-0.4 s; Gemini 3.5 flash-lite 1-5 s (too slow to hold a reply for).
    judge_provider: str = "groq"
    judge_model: str = ""                 # "" = GROQ_MODEL / gemini-3.5-flash-lite
    judge_enabled: bool = True
    judge_input_timeout: float = 0.8      # s an emergency word waits for the judge's reading before the word list decides


    # Exotel (phone calls). Dashboard -> API settings; CALLER_ID is your ExoPhone; APP_ID is the call flow with the
    # Voicebot applet. SUBDOMAIN: api.exotel.com (Singapore cluster) or api.in.exotel.com (Mumbai cluster).
    exotel_account_sid: str = ""
    exotel_api_key: str = ""
    exotel_api_token: str = ""
    exotel_caller_id: str = ""
    exotel_subdomain: str = "api.exotel.com"
    exotel_app_id: str = ""
    # Secret added to the Voicebot URL (wss://<tunnel>/ws?key=<secret>): with the tunnel public, only calls that come
    # from YOUR Exotel account and carry this key start the bot. Generate one: python3 -c "import secrets;print(secrets.token_urlsafe(24))"
    exotel_ws_key: str = ""
    # Demo only: calls from/to this real phone number are treated as the fictional test patient (VOICE_TEST_PATIENT_PHONE)
    demo_caller_phone: str = ""
    voice_test_patient_phone: str = "+919000000101"

    public_base_url: str = "http://localhost:8000"
    emergency_number: str = "108"
    mental_health_helpline: str = "14416"  # Tele-MANAS

    # How long a patient's call context stays cached in Redis
    context_cache_seconds: int = 600

    # Doctor dashboard (api/auth.py): "" = a random secret per process (everyone logged out on restart)
    session_secret: str = ""
    cookie_secure: bool = False            # True when served over https
    demo_doctor_password: str = "nalam-demo-2026"   # seed.py, fictional demo doctors only


settings = Settings()
# Simulated-patient evals (evals/sim) run against their own database so they never touch real call history.
# Not read from .env on purpose: the Pipecat runner reloads .env over the environment.
if os.getenv("NALAM_EVAL_DATABASE_URL"):
    settings.database_url = os.environ["NALAM_EVAL_DATABASE_URL"]
