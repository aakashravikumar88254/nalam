"""Text chat agent (patient doubts, readings, symptoms). Same brain and safety rules as the phone hotline."""

import json
import logging
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone

from sqlalchemy import select

from app import care_plans
from app.agent import guard
from app.agent.llm import LLM, LLMUnavailable, assistant_tool_message
from app.agent.prompts import chat_system_prompt
from app.agent.tools import ToolContext, run_tool, tool_result_json, tool_specs
from app.db import SessionLocal
from app.models import Channel, Conversation, ConversationStatus, Message, Patient, Role
from app.services.context import get_patient_context

log = logging.getLogger("chat")

CHAT_TOOLS = ["log_reading", "log_medication", "log_symptom", "search_health_guide", "create_doctor_ticket", "escalate", "get_patient_context"]
MAX_TOOL_ROUNDS = 5
HISTORY_TURNS = 20

GREETING = {
    "ta": "Vanakkam {name}! Naan Nalam, {doctor} clinic-la irundhu. Ungal maathirai, udal nalam pathi enna venumnaalum kelunga.",
    "hi": "Namaste {name} ji! Main Nalam hoon, {doctor} ke clinic se. Dawai ya sehat ke baare mein kuch bhi poochiye.",
    "te": "Namaskaram {name} garu! Nenu Nalam, {doctor} clinic nundi. Mee mandulu, aarogyam gurinchi emaina adagandi.",
    "en": "Hello {name}! I'm Nalam from {doctor}'s clinic. Ask me anything about your medicines or your health.",
}
FALLBACK = {
    "ta": "Mannikkavum, ippo enakku badhil solla mudiyala. Neenga sonnadhu save aagiyirukku. Konjam neram kazhichu thirumba kelunga.",
    "hi": "Maaf kijiye, abhi main jawab nahi de pa rahi. Aapki baat save ho gayi hai. Thodi der baad phir poochiye.",
    "te": "Kshaminchandi, ippudu nenu javabu ivvalekapotunnanu. Meeru cheppindi save ayyindi. Konchem sepu tarvata malli adagandi.",
    "en": "Sorry, I can't answer right now. What you told me is saved. Please ask again in a minute.",
}


class ChatError(Exception):
    def __init__(self, status: int, detail: str):
        self.status, self.detail = status, detail


@dataclass
class ChatReply:
    reply: str
    emergency: bool
    events: list[dict]
    provider: str | None


async def start_chat(phone: str, year_of_birth: int) -> tuple[Conversation, Patient, str]:
    """Identity check happens here, in code, before any medical detail is available."""
    phone = phone.replace(" ", "")
    async with SessionLocal() as s:
        patient = await s.scalar(select(Patient).where(Patient.phone == phone))
        if patient is None or patient.year_of_birth != year_of_birth:
            raise ChatError(401, "Phone number and year of birth do not match our records.")
        conv = Conversation(patient_id=patient.id, channel=Channel.chat, status=ConversationStatus.in_progress,
                            identity_verified=True, language=patient.language.value)
        s.add(conv)
        await s.flush()
        ctx = await get_patient_context(s, patient.id)
        greeting = GREETING[patient.language.value].format(name=patient.name.split()[0], doctor=ctx["doctor"]["name"])
        s.add(Message(conversation_id=conv.id, role=Role.agent, text=greeting, language=patient.language.value))
        await s.commit()
        return conv, patient, greeting


async def handle_message(conversation_id: uuid.UUID, text: str) -> ChatReply:
    text = text.strip()[:2000]
    async with SessionLocal() as s:
        conv = await s.get(Conversation, conversation_id)
        if conv is None or conv.channel != Channel.chat:
            raise ChatError(404, "Chat not found")
        if conv.status != ConversationStatus.in_progress or not conv.identity_verified:
            raise ChatError(409, "This chat has ended. Please start a new one.")
        patient = await s.get(Patient, conv.patient_id)
        history = (
            await s.scalars(
                select(Message).where(Message.conversation_id == conv.id).order_by(Message.created_at.desc()).limit(HISTORY_TURNS)
            )
        ).all()[::-1]
        # Script decides first; latin-script text falls back to the patient's language (Tamil -> Tanglish fixed texts)
        lang = guard.detect_language(text, fallback=patient.language.value)
        s.add(Message(conversation_id=conv.id, role=Role.patient, text=text, language=lang))
        await s.commit()
        context = await get_patient_context(s, patient.id)

    ctx = ToolContext(patient_id=patient.id, conversation_id=conversation_id, channel=Channel.chat, verified=True)

    # 1. Code-level safety BEFORE the LLM
    lines = [("patient" if m.role == Role.patient else "bot", m.text) for m in history if m.role in (Role.patient, Role.agent)]
    pre = await guard.before_llm(text, ctx, lines[-4:])

    messages: list[dict] = [{"role": "system", "content": chat_system_prompt(context)}]
    for m in history:
        if m.role in (Role.patient, Role.agent):
            messages.append({"role": "user" if m.role == Role.patient else "assistant", "content": m.text})
    messages.append({"role": "user", "content": text})
    for note in pre.notes:
        messages.append({"role": "system", "content": note})

    # 2. LLM with tools
    llm = LLM(prefer="groq")
    reply, provider = "", None
    try:
        for _ in range(MAX_TOOL_ROUNDS):
            msg, provider = await llm.chat(messages, tools=tool_specs(CHAT_TOOLS, care_plans.plan_of(context)))
            if not msg.tool_calls:
                reply = (msg.content or "").strip()
                break
            messages.append(assistant_tool_message(msg))
            for tc in msg.tool_calls:
                try:
                    args = json.loads(tc.function.arguments or "{}")
                except ValueError:
                    args = {}
                result = await run_tool(tc.function.name, args, ctx)
                messages.append({"role": "tool", "tool_call_id": tc.id, "content": tool_result_json(result)})
    except LLMUnavailable as e:
        log.error("chat LLM unavailable: %s", e)
        reply = FALLBACK.get(lang, FALLBACK["en"])

    if not reply or provider is None:
        # LLM down: the fixed safety texts still go out, so an emergency never gets a generic error message.
        if ctx.emergency:
            reply = (guard.SELF_HARM_TEXT if pre.self_harm else guard.EMERGENCY_TEXT).get(lang, guard.EMERGENCY_TEXT["en"])
        elif pre.med_change_request:
            reply = guard.SAFE_MED_REPLY.get(lang, guard.SAFE_MED_REPLY["en"])
        else:
            reply = FALLBACK.get(lang, FALLBACK["en"])

    # 3. Code-level safety AFTER the LLM
    reply, _ = await guard.after_llm(reply, ctx, lang, pre)

    async with SessionLocal() as s:
        s.add(Message(conversation_id=conversation_id, role=Role.agent, text=reply, language=lang))
        await s.commit()

    return ChatReply(reply=reply, emergency=ctx.emergency, events=ctx.events, provider=provider)


async def end_chat(conversation_id: uuid.UUID) -> None:
    async with SessionLocal() as s:
        conv = await s.get(Conversation, conversation_id)
        if conv is None:
            raise ChatError(404, "Chat not found")
        if conv.status == ConversationStatus.in_progress:
            conv.status = ConversationStatus.completed
            conv.ended_at = datetime.now(timezone.utc)
            await s.commit()
