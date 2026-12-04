"""Post-conversation job: transcript -> doctor summary + structured data, then anomaly checks.

Runs in the background after a chat/call ends (FastAPI BackgroundTasks now; move to an arq worker
when the call scheduler is added). Uses Gemini first (better at long summaries), Groq as fallback.
"""

import json
import logging
import re
import uuid

from sqlalchemy import select

from app.agent.llm import LLM, LLMUnavailable
from app.agent.prompts import summary_prompt
from app.db import SessionLocal
from app.models import Conversation, Message, RiskLevel
from app.services.context import get_patient_context, invalidate_context
from app.services.monitoring import run_anomaly_checks

log = logging.getLogger("summarizer")


def _parse_json(text: str) -> dict | None:
    """The summary JSON - also from a reply that was cut off (live call: the output limit was hit mid-JSON, so the
    whole summary was stored as broken text and no care notes were saved). Complete fields are kept."""
    text = re.sub(r"```(?:json)?", "", text or "")
    match = re.search(r"\{.*\}", text, re.S)
    if match:
        try:
            return json.loads(match.group(0))
        except ValueError:
            pass
    out = {}
    if s := re.search(r'"summary"\s*:\s*"((?:[^"\\]|\\.)*)"', text):
        out["summary"] = json.loads(f'"{s.group(1)}"')
    for key in ("readings_reported", "symptoms", "patient_questions", "concerns", "care_notes"):
        if a := re.search(rf'"{key}"\s*:\s*(\[[^\]]*\])', text):
            try:
                out[key] = json.loads(a.group(1))
            except ValueError:
                pass
    for key in ("adherence", "risk_level"):
        if v := re.search(rf'"{key}"\s*:\s*"([^"]*)"', text):
            out[key] = v.group(1)
    return out or None


async def process_finished_conversation(conversation_id: uuid.UUID) -> None:
    async with SessionLocal() as s:
        conv = await s.get(Conversation, conversation_id)
        if conv is None:
            return
        messages = (await s.scalars(select(Message).where(Message.conversation_id == conversation_id).order_by(Message.created_at))).all()
        patient_turns = [m for m in messages if m.role.value == "patient"]

        if patient_turns:
            context = await get_patient_context(s, conv.patient_id)
            transcript = "\n".join(f"{m.role.value.upper()}: {m.text}" for m in messages)
            try:
                msg, provider = await LLM(prefer="gemini").chat(
                    [{"role": "user", "content": summary_prompt(transcript, context)}], temperature=0.1, max_tokens=2500
                )
                data = _parse_json(msg.content)
                if data:
                    conv.summary = data.get("summary")
                    conv.extracted = data | {"_provider": provider}
                    if data.get("risk_level") in {r.value for r in RiskLevel}:
                        conv.risk_level = RiskLevel(data["risk_level"])
                else:
                    conv.summary = (msg.content or "")[:2000]
            except LLMUnavailable as e:
                log.error("summary skipped: %s", e)

        await run_anomaly_checks(s, conv.patient_id, conversation_id)
        await s.commit()
        care_notes = (conv.extracted or {}).get("care_notes") if patient_turns else None
        talk_needs = (conv.extracted or {}).get("talk_needs") if patient_turns else None
    if isinstance(talk_needs, dict):   # learned from this call: how to talk with them next time (voice/adapt.py)
        from app.voice import adapt
        changes = {}
        if talk_needs.get("hard_to_hear") is True:
            changes["hearing"] = True
        if talk_needs.get("needs_more_time") is True:
            changes["more_time"] = True
        cm = {str(k): adapt.now_iso() for k in talk_needs.get("cannot_measure") or [] if isinstance(k, str)}
        cm |= {str(k): None for k in talk_needs.get("can_measure_again") or [] if isinstance(k, str)}
        if cm:
            changes["cannot_measure"] = cm
        if changes:
            await adapt.update(conv.patient_id, changes, source="call summary")
    if care_notes:   # what a nurse would remember about the person, for the next calls (the doctor can remove any)
        from app.agent.followup import save_care_notes
        await save_care_notes(conv.patient_id, conversation_id, care_notes)
    if patient_turns:   # notes pile up over months: rewrite them into one short profile now and then
        from app.agent.followup import consolidate_profile
        await consolidate_profile(conv.patient_id)
    await invalidate_context(conv.patient_id)
