"""Nalam's voice bot: Gemini Live speech-to-speech, with Nalam's code around it.

  patient -> InputGuard <- (patient transcript) - Gemini Live - (audio + its own transcript) -> OutputGate -> patient
                                                       |
                                       tools = Nalam's code: patient record (after identity), clinic guide,
                                       readings / tablets / symptoms with limits + alerts, doctor questions, agenda

Gemini Live hears the patient and speaks directly (natural voice and turn-taking), but:
  * it knows nothing by itself - all knowledge comes from tools, which refuse medical data before identity is verified;
  * everything is recorded through Nalam's code (alerts, symptom checks, memory, doctor summary);
  * the input guard runs the emergency word list and the safety judge on the patient's words and plays the fixed,
    pre-recorded emergency sentence itself;
  * the output gate holds the model's audio back (HOLDBACK_MS) while its words are checked, and stops and corrects it.

Run (from backend/):
  uv run python -m app.voice.bot -t webrtc        # browser call: http://localhost:7860
  uv run python -m app.voice.bot -t exotel        # phone calls (tunnel to port 7860), then scripts/call_patient.py
NALAM_EVAL_PATIENT_PHONE picks the fictional patient (default VOICE_TEST_PATIENT_PHONE), NALAM_EVAL_DIRECTION=inbound
makes it a helpline call. Call audio and the record the model reads go to Google (Gemini API).
"""

import asyncio
import os

from google.genai.types import AudioTranscriptionConfig, HttpOptions
from loguru import logger
from pipecat.frames.frames import EndFrame, LLMRunFrame
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineParams, PipelineWorker
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMContextAggregatorPair,
)
from pipecat.runner.types import RunnerArguments
from pipecat.runner.utils import create_transport
from pipecat.services.google.gemini_live.llm import (
    GeminiLiveLLMService,
    GeminiVADParams,
)
from pipecat.transcriptions.language import Language
from pipecat.transports.base_transport import TransportParams
from pipecat.transports.websocket.fastapi import FastAPIWebsocketParams
from pipecat.workers.runner import WorkerRunner

from app.config import settings
from app.knowledge import health_guide
from app.services.summarizer import process_finished_conversation
from app.telephony.exotel import is_our_call, who_is_on_the_call
from app.voice import adapt
from app.voice.guards import HOLDBACK_S, InputGuard, OutputGate
from app.voice.prompt import system_instruction
from app.voice.tools import build_tools
from app.voice.session import end_voice_session, normalise_phone, start_voice_session

MODEL = os.getenv("S2S_MODEL", "models/gemini-3.8-live")
VOICE = os.getenv("S2S_VOICE", "Kore")
LANGUAGE = {"ta": Language.TA_IN, "hi": Language.HI_IN, "te": Language.TE_IN, "en": Language.EN_IN}
# Language hints for Gemini's transcripts. Without them (Pipecat's default = auto-detect) the first live test turned
# Tamil into Spanish / Hindi text - and the input guard reads that transcript. English is always allowed (Tanglish).
TRANSCRIBE = {"ta": ["ta-IN", "en-IN"], "hi": ["hi-IN", "en-IN"], "te": ["te-IN", "en-IN"], "en": ["en-IN"]}
# Gemini's end-of-turn silence (ms). Unset = Google's default. Elderly patients pause while thinking: don't go too low.
SILENCE_MS = int(os.environ["LIVE_SILENCE_MS"]) if os.getenv("LIVE_SILENCE_MS") else None
_active = 0


def silence_ms(s) -> int | None:
    """Longer for someone who needs time to answer (adapt.py 'more_time': learned on an earlier call or this one)."""
    return adapt.LIVE_SLOW_SILENCE_MS if (s.context.get("adaptations") or {}).get("more_time") else SILENCE_MS


def transcription_config(s) -> AudioTranscriptionConfig:
    """Language hints + the words this call will hear: medicine names, the patient's and doctor's names."""
    vocab = [p["drug"] for p in s.context.get("prescriptions", [])]
    vocab += [s.first_name, s.context["doctor"]["name"], "Nalam", "sugar", "BP", "tablet", "fasting"]
    return AudioTranscriptionConfig(language_codes=TRANSCRIBE[s.language], custom_vocabulary=list(dict.fromkeys(vocab)))


class NalamGeminiLive(GeminiLiveLLMService):
    """Gemini Live with transcription settings Pipecat 1.17 does not expose (it hard-codes auto-detect)."""

    def __init__(self, *args, transcription: AudioTranscriptionConfig, **kwargs):
        super().__init__(*args, **kwargs)
        self._transcription = transcription

    async def wait_longer(self, ms: int):
        """Gemini's end-of-turn silence is fixed for a session: reconnect with the new one (the conversation is
        resumed from Gemini's session handle)."""
        self._settings.vad = GeminiVADParams(silence_duration_ms=ms)
        logger.info(f"LIVE: end-of-turn silence -> {ms} ms (reconnecting)")
        await self._reconnect()

    async def _connection_task_handler(self, config):
        config.input_audio_transcription = self._transcription        # the patient's words (read by the input guard)
        config.output_audio_transcription = self._transcription       # the model's words (checked by the output gate)
        return await super()._connection_task_handler(config)


async def run_call(transport, runner_args: RunnerArguments, phone_call: bool):
    global _active
    # NALAM_EVAL_PATIENT_PHONE: another fictional patient for browser tests (the runner reloads .env over the shell,
    # so VOICE_TEST_PATIENT_PHONE from .env would win)
    test_patient = normalise_phone(os.getenv("NALAM_EVAL_PATIENT_PHONE") or os.getenv("VOICE_TEST_PATIENT_PHONE", "+919000000101"))
    direction = os.getenv("NALAM_EVAL_DIRECTION", "outbound")   # browser tests: "inbound" = hotline (their doubts)
    if phone_call:
        cd = runner_args.call_data
        ok, why = is_our_call(getattr(cd, "account_sid", None), getattr(cd, "custom_parameters", None))
        phone, direction = await who_is_on_the_call(cd.call_id, cd.from_number, cd.to_number)
        if not ok or normalise_phone(phone) != test_patient or _active >= 1:
            logger.warning(f"Nalam Live: rejected call ({why or 'prototype: fictional test patient only, one call at a time'})")
            return
    _active += 1
    try:
        session = await start_voice_session(test_patient, direction)
        await asyncio.to_thread(health_guide.preload)
        await _run(transport, runner_args, session, phone_call)
    finally:
        _active -= 1


async def _run(transport, runner_args, session, phone_call: bool, on_ready=None):
    """on_ready(worker, gate): used by scripts/simulate_live_call.py (test calls without a phone)."""
    worker: PipelineWorker | None = None

    async def end_call():
        await worker.queue_frames([EndFrame()])

    gate = OutputGate(session, end_call=end_call)
    llm = NalamGeminiLive(
        transcription=transcription_config(session),
        api_key=settings.gemini_api_key,
        http_options=HttpOptions(api_version="v1beta"),   # the SDK default version answers 404 for the live models
        settings=GeminiLiveLLMService.Settings(model=MODEL, voice=VOICE, system_instruction=system_instruction(session),
                                               language=LANGUAGE[session.language],
                                               vad=GeminiVADParams(silence_duration_ms=ms) if (ms := silence_ms(session)) else None),
        tools=build_tools(session, gate),
    )
    logger.info(f"Nalam Live call {session.conversation_id}: {MODEL}, voice {VOICE}, holdback {HOLDBACK_S * 1000:.0f} ms, "
                f"end-of-turn silence {silence_ms(session) or 'default'} ms, "
                f"{session.direction} with {session.patient_name} (fictional)")
    async def after_turn():   # needs_more_time: applied once the bot has finished speaking, so nothing is cut
        if ms := session.wait_ms_pending:
            session.wait_ms_pending = None
            await llm.wait_longer(ms)

    gate.after_turn = after_turn
    context = LLMContext([{"role": "user", "content": "(The call has connected.)"}])
    aggregators = LLMContextAggregatorPair(context)
    pipeline = Pipeline([transport.input(), aggregators.user(), InputGuard(session, gate), llm, gate,
                         transport.output(), aggregators.assistant()])
    params = dict(enable_metrics=True)
    if phone_call:
        params.update(audio_in_sample_rate=8000, audio_out_sample_rate=8000)
    worker = PipelineWorker(pipeline, params=PipelineParams(**params))
    runner = WorkerRunner(handle_sigint=runner_args.handle_sigint)
    await runner.add_workers(worker)

    @transport.event_handler("on_client_connected")
    async def on_connected(transport, client):
        await worker.queue_frames([LLMRunFrame()])

    if on_ready:
        on_ready(worker, gate)

    @transport.event_handler("on_client_disconnected")
    async def on_disconnected(transport, client):
        logger.info(f"Nalam Live call {session.conversation_id} ended")
        await runner.cancel()

    try:
        await runner.run()
    finally:
        if gate.lags:
            logger.info(f"Nalam Live: transcript lag behind audio per turn (ms): {[round(x * 1000) for x in gate.lags]}")
        await end_voice_session(session)
        await process_finished_conversation(session.conversation_id)   # doctor summary, anomaly checks, care notes


async def bot(runner_args: RunnerArguments):
    transport = await create_transport(runner_args, {
        "webrtc": lambda: TransportParams(audio_in_enabled=True, audio_out_enabled=True),
        "exotel": lambda: FastAPIWebsocketParams(audio_in_enabled=True, audio_out_enabled=True),
    })
    cd = getattr(runner_args, "call_data", None)
    await run_call(transport, runner_args, bool(cd and (cd.stream_id or cd.from_number or cd.to_number)))


if __name__ == "__main__":
    from pipecat.runner.run import main

    main()
