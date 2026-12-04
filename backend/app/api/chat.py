import uuid

from fastapi import APIRouter, BackgroundTasks, HTTPException
from pydantic import BaseModel, Field

from app.agent import chat
from app.services.summarizer import process_finished_conversation

router = APIRouter(prefix="/api/chat", tags=["chat"])


class StartChat(BaseModel):
    phone: str = Field(examples=["+919000000101"])
    year_of_birth: int = Field(ge=1900, le=2026, examples=[1952])


class SendMessage(BaseModel):
    text: str = Field(min_length=1, max_length=2000)


@router.post("/start")
async def start(body: StartChat):
    try:
        conv, patient, greeting = await chat.start_chat(body.phone, body.year_of_birth)
    except chat.ChatError as e:
        raise HTTPException(e.status, e.detail)
    return {"conversation_id": conv.id, "patient_name": patient.name, "language": patient.language.value, "greeting": greeting}


@router.post("/{conversation_id}/message")
async def message(conversation_id: uuid.UUID, body: SendMessage):
    try:
        r = await chat.handle_message(conversation_id, body.text)
    except chat.ChatError as e:
        raise HTTPException(e.status, e.detail)
    return {"reply": r.reply, "emergency": r.emergency, "events": r.events, "provider": r.provider}


@router.post("/{conversation_id}/end")
async def end(conversation_id: uuid.UUID, background: BackgroundTasks):
    try:
        await chat.end_chat(conversation_id)
    except chat.ChatError as e:
        raise HTTPException(e.status, e.detail)
    background.add_task(process_finished_conversation, conversation_id)
    return {"ended": True}
