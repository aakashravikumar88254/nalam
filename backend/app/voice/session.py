"""Per-call setup: who is the patient, which conversation row, and the call's state shared by tools and guards."""

import asyncio
import re
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone

from sqlalchemy import select

from app.agent.tools import DOSE_DUE_HOUR, ToolContext, now_ist
from app.db import SessionLocal
from app.models import Channel, Conversation, ConversationStatus, Message, Patient, Role
from app.services.context import get_patient_context

IST = timezone(timedelta(hours=5, minutes=30))


@dataclass
class VoiceSession:
    patient_id: uuid.UUID
    patient_name: str
    language: str          # "ta" | "hi" | "en"
    direction: str         # "outbound" (daily check-in) | "inbound" (hotline)
    context: dict          # cached patient context (prescriptions, doctor rules, readings...)
    tools: ToolContext
    # nurse logic (voice/checkin.py)
    symptom_check: dict = field(default_factory=dict)      # the symptom being checked right now
    checked_categories: set = field(default_factory=set)   # symptoms already checked in this call (not twice)
    checked_said: set = field(default_factory=set)         # what the patient said for each check (same words: not twice)
    answered_questions: set = field(default_factory=set)   # care-plan question ids answered in this call
    followed_up: set = field(default_factory=set)          # earlier symptoms / doctor replies handled in this call
    memory_refs: dict = field(default_factory=dict)        # short refs the model uses ("S1", "R1") -> database ids
    readings_heard: dict = field(default_factory=dict)     # kind -> {values, turn}: the judge heard it, not saved yet
    readings_saved: dict = field(default_factory=dict)     # kind -> values saved in this call
    closing: bool = False                                  # goodbye: no more questions
    # the call's agenda (voice/tools.py) and how the patient sounds (safety/voice_tone.py)
    voice_asked: dict = field(default_factory=dict)        # voice sign -> patient turn when it was first asked about
    voice_heard: dict = field(default_factory=dict)        # voice sign -> patient turns it was heard on
    end_reminded: bool = False                             # end_call already sent the model back once for open items
    agenda_skipped: set = field(default_factory=set)       # agenda items the patient couldn't answer
    agenda_hinted: dict = field(default_factory=dict)      # agenda item -> patient turn when it was handed to the model
    agenda_reminded: bool = False                          # end_call already sent the model back once for the agenda
    wait_ms_pending: int | None = None                     # longer end-of-turn wait, applied after the bot's turn
    last_patient_at: float = 0.0                           # time.monotonic() of the patient's last words
    verify_turn: int = -1                                  # patient turn of the last identity try (one try per answer)
    pending_notes: list = field(default_factory=list)      # quiet notes for the model, sent at a safe moment
    year_confirm_asked: bool = False                       # asked once "1952 or 1982?" (model and transcript differed)
    year_digits_asked: bool = False                        # asked once for the year digit by digit (sound-alike decades)

    @property
    def conversation_id(self) -> uuid.UUID:
        return self.tools.conversation_id

    @property
    def first_name(self) -> str:
        return self.patient_name.split()[0]

    @property
    def address(self) -> str:
        """How to address the patient politely: 'Lakshmi Amma', 'Kamala ji' - not the full name every time."""
        gender = (self.context.get("patient", {}).get("gender") or "").lower()
        if self.language == "ta":
            return f"{self.first_name} {'Ayya' if gender.startswith('m') else 'Amma'}"
        if self.language == "hi":
            return f"{self.first_name} ji"
        if self.language == "te":
            return f"{self.first_name} garu"
        # English calls too: a bare first name is rude to an Indian elder (eval run); "Venkatesh Sir" / "Joseph Sir"
        return f"{self.first_name} {'Sir' if gender.startswith('m') else 'Madam'}"

    def dose_slots_to_ask(self) -> list[tuple[str, str]]:
        """Which doses to ask about, based on the time of the call: [(slot, 'today'|'yesterday'), ...]."""
        hour = now_ist().hour
        if hour < 12:
            wanted = [("night", "yesterday"), ("morning", "today")]
        elif hour < 18:
            wanted = [("morning", "today"), ("afternoon", "today")]
        else:
            wanted = [("morning", "today"), ("afternoon", "today"), ("night", "today")]
        prescribed = {slot for p in self.context["prescriptions"] for slot in p["when"]}
        # never a dose log_medication would refuse as not due yet (eval run at 1 AM asked this morning's tablets twice)
        return [(slot, day) for slot, day in wanted
                if slot in prescribed and not (day == "today" and hour < DOSE_DUE_HOUR[slot])]


def normalise_phone(phone: str) -> str:
    """'09000000101', '9000000101', '+91 90000 00101' -> '+919000000101' (Indian numbers)."""
    digits = re.sub(r"\D", "", phone or "")
    return f"+91{digits[-10:]}" if len(digits) >= 10 else phone


async def start_voice_session(phone: str, direction: str = "outbound") -> VoiceSession:
    phone = normalise_phone(phone)
    async with SessionLocal() as s:
        patient = await s.scalar(select(Patient).where(Patient.phone == phone))
        if patient is None:
            raise ValueError(f"No patient with phone {phone}")
        conv = Conversation(
            patient_id=patient.id,
            channel=Channel.voice_inbound if direction == "inbound" else Channel.voice_outbound,
            status=ConversationStatus.in_progress,
            language=patient.language.value,
        )
        s.add(conv)
        await s.commit()
        context = await get_patient_context(s, patient.id)

    tools = ToolContext(patient_id=patient.id, conversation_id=conv.id, channel=conv.channel, verified=False)
    return VoiceSession(
        patient_id=patient.id,
        patient_name=patient.name,
        language=patient.language.value,
        direction=direction,
        context=context,
        tools=tools,
    )


_background: set = set()


async def log_turn(session: VoiceSession, role: Role, text: str, wait: bool = True) -> None:
    """wait=False: the database write runs in the background (the call doesn't wait for Postgres)."""
    if not text.strip():
        return
    lines = session.tools.recent_lines
    lines.append(("patient" if role == Role.patient else "bot", text.replace(" [interrupted]", "").strip()))
    del lines[:-12]
    if role == Role.patient:
        session.tools.patient_turn += 1

    async def write():
        async with SessionLocal() as s:
            s.add(Message(conversation_id=session.conversation_id, role=role, text=text.strip(), language=session.language))
            await s.commit()
    if wait:
        await write()
        return
    task = asyncio.get_running_loop().create_task(write())
    _background.add(task)
    task.add_done_callback(_background.discard)


async def end_voice_session(session: VoiceSession) -> None:
    async with SessionLocal() as s:
        conv = await s.get(Conversation, session.conversation_id)
        if conv and conv.status == ConversationStatus.in_progress:
            conv.status = ConversationStatus.completed
            conv.ended_at = datetime.now(timezone.utc)
            await s.commit()
