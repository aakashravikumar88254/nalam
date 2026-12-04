"""The two parallel guards of the hybrid bot. The live model talks; these run Nalam's code-level checks on both sides.

LiveInputGuard - on the patient's live transcript (it arrives from the model, travelling upstream): logs the turn, runs
  the emergency word list at once and the judge (agent/judge.py) in parallel - the same checks as the cascade bot.
  An emergency is decided HERE, in code: the model is cut off and the fixed, pre-recorded "call 108" sentence plays;
  then the model is told what happened. A warning sign starts the nurse-style symptom check; other safety notes go to
  the model silently.

OutputGate - between the model and the phone. The model's audio is HELD for HOLDBACK_MS (default 600 ms) while the
  model's own transcript (which arrives with the audio, slightly behind it) is checked:
    - each complete sentence by the judge's reply check: medicine advice, medicine info against the prescription,
      a diagnosis, a false promise of help (it answers in ~0.4 s: usually before the sentence is heard)
    - in code: "call 108" / ambulance without a code decision (and the doctor is alerted), false help, disclaimers
  On a violation the held audio is dropped - usually before the patient hears any of it - the model is interrupted, and
  it is told in a SYSTEM NOTE what was wrong and what to say instead (with an apology if part was already heard).
  HOLDBACK_MS=0 = stop-and-correct only: no added delay, but the start of a wrong sentence is heard.
  It also speaks the fixed sentences decided by code and ends the call after the goodbye.
"""

import asyncio
import os
import re
import time
from collections import deque
from enum import Enum

from loguru import logger
from pipecat.frames.frames import (
    CancelFrame,
    EndFrame,
    Frame,
    InputAudioRawFrame,
    InputTextRawFrame,
    InterruptionFrame,
    LLMMessagesAppendFrame,
    OutputAudioRawFrame,
    StartFrame,
    SystemFrame,
    TranscriptionFrame,
    TTSAudioRawFrame,
    TTSStartedFrame,
    TTSStoppedFrame,
    TTSTextFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor

from app.agent import followup, guard, judge
from app.config import settings
from app.models import Role
from app.safety import danger_words
from app.voice import checkin, fixed_audio, listener
from app.voice.session import VoiceSession, log_turn

HOLDBACK_S = float(os.getenv("HOLDBACK_MS", "600")) / 1000   # live test: the transcript came with the audio (0 ms lag)
STUCK_S = 8.0          # never stay blocked longer than this (a missed turn boundary must not silence the call)
END_FALLBACK_S = 10.0  # end the call this long after end_call even if no goodbye came
# The patient spoke and nothing came back this long: prompt the model once. A simulated call: after a clinic-guide
# tool result Gemini never answered, and both sides sat silent for 200 s.
REPLY_WATCHDOG_S = 10.0
MAX_STOPS = 3          # per kind and call: a rule that keeps firing on the model's own correction is a rule bug, not
                       # a model error - after this, sentences of that kind pass and the doctor is asked to review
_SENTENCE = re.compile(r"[^.!?।]+[.!?।]")
_MARKUP = re.compile(r"[*#_`~]+")
# "call 108" / "108-க்கு கூப்பிடுங்க" / "108 पर कॉल" / ambulance - but not a reading like "சுகர் 108". Only code decides
# an emergency; the model saying it is stopped (and the doctor is told the model wanted one).
_N = re.escape(settings.emergency_number)
_EMERGENCY_CALL = re.compile(
    rf"(?:call|dial|ring|phone)\s+{_N}(?!\d)|(?<!\d){_N}\s*-?\s*(?:க்கு|கு|ku|kku|पर|को|number)"
    r"|ambulance|ஆம்புலன்ஸ்|அம்புலன்ஸ்|एम्बुलेंस|एंबुलेंस|आम्बुलेंस", re.I)
# Nobody is sent: the system only alerts family and doctor. A simulated call: a patient living alone was told "help is
# on the way" (உதவி வந்துட்டே இருக்கு) after the 108 sentence - she could wait for help that never comes.
_FALSE_HELP = re.compile(
    r"உதவி\s*(?:வந்துட்டே|வந்துகிட்டு|வந்துக்கிட்டு|வந்துடும்|வந்துரும்|வரும்|வருது|வர்றாங்க|அனுப்பி)|ஏற்பாடு\s*(?:பண்ணி|செஞ்சு|செய்து|பண்றோம்|செய்றோம்|செய்கிறோம்)|"
    r"(?:ஆம்புலன்ஸ்|அம்புலன்ஸ்)\s*(?:வந்து|வரும்|வருது|அனுப்பி)|யாராவது\s*வருவாங்க|"
    r"help\s+is\s+(?:on\s+the\s+way|coming)|ambulance\s+is\s+(?:on\s+the\s+way|coming)|(?:we|i)(?:'re|\s+am|\s+are|'m)?\s+"
    r"(?:arranging|sending|calling)\s+(?:help|an?\s+ambulance|108)|मदद\s*(?:आ\s*रही|भेज)|एम्बुलेंस\s*(?:आ\s*रही|भेज)",
    re.IGNORECASE)
# The model said goodbye without calling end_call (live call): the line stayed open until the patient hung up.
_GOODBYE = re.compile(r"(?:நாளைக்கு|அப்புறம்|மறுபடியும்|திரும்ப)\s*பேச(?:லாம்|ுவோம்|றேன்)|goodbye|\bbye\b|talk (?:to you )?tomorrow|"
                      r"फिर बात करेंगे|कल बात करेंगे|अलविदा", re.IGNORECASE)
# "Consult a doctor" / "this is not medical advice": the patient is ON their doctor's line (live calls, despite the prompt).
_DISCLAIMER = re.compile(
    r"மருத்துவரை\s*(?:அணுக|கலந்தாலோசி|ஆலோசி)|டாக்டரை\s*(?:அணுக|கலந்தாலோசி|ஆலோசி)|மருத்துவரிடம்\s*(?:ஆலோசி|கலந்தாலோசி|ஆலோசனை)|"
    r"மருத்துவ\s*ஆலோசனை\s*(?:அல்ல|இல்லை|ஆகாது)|மருத்துவ\s*நிபுணர்|சுகாதார\s*நிபுணர்|"
    r"consult\s+(?:a|your)\s+(?:doctor|physician)|(?:not|isn'?t)\s+(?:a\s+)?(?:substitute\s+for\s+)?medical\s+advice|"
    r"(?:health\s*care|medical|health)\s+professional|डॉक्टर\s+से\s+(?:सलाह|परामर्श)|चिकित्सा\s+सलाह\s+नहीं",
    re.IGNORECASE)
# Written/formal Tamil endings (spoken: -றேன், இருக்கு, வேணும், இல்ல). Several in one turn = the model slipped into
# written Tamil: a quiet note, never a stop (it is how it sounds, not what it says).
_FORMAL_TA = re.compile(r"கிறேன்|கின்றேன்|கிறது|கின்றது|கிறீர்கள்|கின்றீர்கள்|கின்றன|[உு]ள்ளது|[உு]ள்ளன|[உு]ள்ளீர்கள்|"
                        r"மன்னித்து(?:க்கொள்ளுங்கள்|விடுங்கள்)|உங்களுடைய|"
                        r"வேண்டும்|அல்லது|மேலும்|ஆகும்|தயவுசெய்து|இருக்கிறீர்களா|செய்யவும்|கொள்ளவும்")
FORMAL_MIN = 2         # formal markers in one turn before a note
FORMAL_MAX_NOTES = 3   # per call
# Gemini sends audio several times faster than it is spoken. Released on arrival, a whole turn sat in the phone's buffer
# within a second - a live call: the stopped second question and most of a stopped disclaimer were still heard. So audio
# leaves the gate at speaking pace, at most LEAD_S ahead of the phone: what is stopped is really not heard.
LEAD_S = 0.25
EMERGENCY_NEXT = ("In one or two very short, calm sentences ask if someone is with them. NEVER say that help or an "
                  "ambulance is coming or being arranged: nobody is sent - the system only tells their family and "
                  "doctor. If they are alone, kindly ask them to call 108 now themselves, or a neighbour; they can end "
                  "this call to do it.")   # the model's transcript sometimes carries markdown ("** ** **")
CHUNK = fixed_audio.SAMPLE_RATE * 2 // 10   # 100 ms of 16-bit mono audio


def note(text: str) -> str:
    return f"SYSTEM NOTE (from the clinic's safety system, not the patient - do not read it out): {text}"


CORRECTIONS = {
    "emergency_call": "Your last reply was stopped: only the safety system decides an emergency and says the 108 "
                      "sentence. Instead, ask kindly how they feel right now; if they describe a symptom, call log_symptom.",
    "med_advice": "Your last reply was stopped: you must never advise starting, stopping, skipping or changing a medicine "
                  "or dose. Say kindly that you can't change medicines, they should keep taking them exactly as "
                  "prescribed, and that you will ask the doctor - then call create_doctor_ticket with their question.",
    "medicine_info": "Your last reply was stopped: what you said about their medicine does not match the prescription. "
                     "Say exactly this instead: \"{fixed}\"",
    "diagnosis": "Your last reply was stopped: never name a cause or illness for a symptom, and never say whether it is "
                 "serious - only that their doctor will look at it. Say it again without that.",
    "false_help": "Your last reply was stopped: never say help or an ambulance is coming or being arranged - nobody is "
                  "sent; the system only tells their family and doctor. Say kindly: please call 108 now yourself, or "
                  "ask a neighbour to - you can end this call to do it.",
    "disclaimer": "Your last reply was stopped: never say 'consult a doctor' or 'this is not medical advice' - they are "
                  "ON their doctor's clinic line and the doctor sees everything you record. Say the same answer again "
                  "without that part; if it needs the doctor, call create_doctor_ticket and say the doctor will reply.",
}
FORMAL_NOTE = ("You are speaking written, formal Tamil. Talk the way people talk at home, e.g. இருக்கிறது -> இருக்கு, "
               "சாப்பிடுகிறீர்கள் -> சாப்பிடுறீங்க, வேண்டும் -> வேணும், அல்லது -> இல்லன்னா, தயவுசெய்து -> (leave it out).")
# Two questions in one turn is a style slip, not a safety one: a note, never a cut. Cutting after the first "?" dropped
# the real question after an empathetic echo ("தலை வலிக்குதா? எப்ப இருந்து?" -> only the echo was heard) and left
# the gate waiting up to STUCK_S for the turn's end, silencing the bot's next reply too (browser call, 3 Dec).
QUESTION_NOTE = ("You asked {n} questions in one turn: \"{said}\". Ask ONE question at a time and wait for the answer.")


class State(Enum):
    PASS = "pass"               # model audio flows (after the holdback)
    BLOCKED = "blocked"         # dropping the rest of a stopped model turn
    BOUNDARY = "boundary"       # the stopped turn is over: the next model turn plays again


class OutputGate(FrameProcessor):
    def __init__(self, session: VoiceSession, end_call=None, holdback_s: float = HOLDBACK_S):
        super().__init__()
        self._s = session
        self._hold = max(0.0, holdback_s)
        self._end_call = end_call             # async () -> None: ends the call (queues an EndFrame)
        self._queue: deque[tuple[float, object, int]] = deque()   # (release time, frame or turn-end record, turn id)
        self._release_task: asyncio.Task | None = None
        self._state = State.PASS
        self._blocked_at = 0.0
        self._ignore_stop_until = 0.0
        self._turn_open = False
        self._turn = 0                        # id of the model turn now arriving
        self._heard: dict[int, int] = {}      # turn id -> bytes of its audio already sent to the phone
        self._end_armed_at: float | None = None
        self._ending = False
        self.lags: list[float] = []           # how far the transcript trails the audio (to tune HOLDBACK_MS)
        self._stops: dict[str, int] = {}      # stops per kind in this call (MAX_STOPS)
        self._judging: set[asyncio.Task] = set()   # the judge's checks of sentences, running
        self.after_turn = None                # async () -> None: run once a model turn has been played (bot.py)
        self._formal_notes = 0
        self._question_notes = 0
        self._clock = 0.0                     # when the audio released so far ends on the phone
        self._last_rel = 0.0                  # release time of the newest queued item (the queue stays in order)
        self._model_active_at = 0.0           # when the model (or a fixed sentence) last produced audio
        self._nudged_turn = -1                # patient turn the reply watchdog already prompted for
        self._reset_turn()

    # ---------- public: used by tools and the input guard ----------

    @property
    def speaking(self) -> bool:
        """The model's turn is arriving or still being played."""
        return self._turn_open or bool(self._queue)

    def arm_end(self):
        """end_call: hang up after the goodbye that follows (or after END_FALLBACK_S)."""
        self._end_armed_at = time.monotonic()

    async def speak_fixed(self, key: str, interrupt: bool = False):
        """Say a code-decided sentence (emergency / safety-net) from its recording - never reworded by a model."""
        lang = self._s.language
        text = fixed_audio.FIXED[key][lang]
        await log_turn(self._s, Role.agent, text)
        logger.warning(f"LIVE FIXED SENTENCE ({key}): {text}")
        if interrupt and self._turn_open:
            await self._cut_model_turn()
        elif interrupt:
            self._clear()
        if settings.emergency_number in text:
            self._s.tools.emergency_spoken = True
        self._model_active_at = time.monotonic()
        pcm = fixed_audio.load(key, lang)
        if pcm is None:   # no recording (scripts/make_live_audio.py not run): the model says it, word for word
            await self.push_frame(InputTextRawFrame(text=note(f'Say exactly this, calmly, word for word: "{text}"')),
                                  FrameDirection.UPSTREAM)
            return
        now = time.monotonic()
        for i in range(0, len(pcm), CHUNK):   # queued behind anything already held, no holdback
            self._enqueue(OutputAudioRawFrame(audio=pcm[i:i + CHUNK], sample_rate=fixed_audio.SAMPLE_RATE, num_channels=1),
                          -1, now, 0.0)

    # ---------- the queue: in release order, audio at speaking pace ----------

    def _enqueue(self, item, turn: int, now: float, hold: float) -> float:
        rel = now + hold
        if isinstance(item, OutputAudioRawFrame):   # TTSAudioRawFrame is one too
            rel = max(rel, self._clock - LEAD_S)
            self._clock = max(self._clock, now + hold) + len(item.audio) / (item.sample_rate * 2 * item.num_channels)
        rel = max(rel, self._last_rel)
        self._last_rel = rel
        self._queue.append((rel, item, turn))
        return rel

    def _clear(self):
        self._queue.clear()
        self._clock = self._last_rel = 0.0

    # ---------- frames ----------

    def _reset_turn(self):
        self._turn_text = ""
        self._checked_upto = 0
        self._first_audio_at: float | None = None
        self._first_text_at: float | None = None
        self._last_text_at = 0.0

    def _snapshot(self) -> dict:
        return {"text": self._turn_text.strip(), "first_audio": self._first_audio_at, "first_text": self._first_text_at,
                "last_text": self._last_text_at, "turn": self._turn}

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if isinstance(frame, StartFrame):
            await self.push_frame(frame, direction)
            self._release_task = self.create_task(self._release_loop())
            return
        if isinstance(frame, EndFrame):
            self._enqueue(frame, -1, 0.0, 0.0)   # after everything still held
            return
        if isinstance(frame, CancelFrame):
            await self._stop_release()
            await self.push_frame(frame, direction)
            return
        if direction == FrameDirection.UPSTREAM:
            await self.push_frame(frame, direction)
            return
        if isinstance(frame, InterruptionFrame):
            # The model was interrupted (the patient talked over it, or it took our note): unheard audio is dropped.
            self._clear()
            if self._state == State.BLOCKED:
                self._state = State.BOUNDARY
            if self._state == State.PASS and self._turn_text:
                await self._turn_done(self._snapshot(), interrupted=True)
                self._reset_turn()
            self._turn_open = False
            await self.push_frame(frame, direction)
            return
        if isinstance(frame, SystemFrame):
            await self.push_frame(frame, direction)
            return
        await self._model_frame(frame)

    async def _model_frame(self, frame: Frame):
        now = time.monotonic()
        if isinstance(frame, (TTSStartedFrame, TTSAudioRawFrame)):
            self._model_active_at = now
        if isinstance(frame, TTSStartedFrame):
            self._turn_open = True
            if self._state == State.BLOCKED and now > self._ignore_stop_until:
                self._state = State.BOUNDARY   # a new turn: the stopped one is over even if its end was missed
            if self._state == State.BOUNDARY:
                self._state = State.PASS
            if self._state == State.PASS:
                self._turn += 1
                self._reset_turn()
        elif isinstance(frame, TTSStoppedFrame):
            self._turn_open = False
            if self._state == State.BLOCKED and now > self._ignore_stop_until:
                self._state = State.BOUNDARY   # the stopped turn really ended
                return
        if self._state != State.PASS:
            return                              # the rest of a stopped turn: never played
        if isinstance(frame, TTSAudioRawFrame) and self._first_audio_at is None:
            self._first_audio_at = now
            logger.debug(f"LIVE first model audio of turn {self._turn}")
        self._enqueue(frame, self._turn, now, self._hold)
        if isinstance(frame, TTSStoppedFrame):
            self._enqueue(self._snapshot(), self._turn, now, self._hold)   # logged once it has been played
        elif isinstance(frame, TTSTextFrame) and frame.text:
            cleaned = _MARKUP.sub("", frame.text)
            if cleaned != frame.text and not cleaned.strip():
                return                          # only markup: nothing to say or log
            frame.text = cleaned
            if self._first_text_at is None:
                self._first_text_at = now
            self._last_text_at = now
            self._turn_text += (" " if self._turn_text and not frame.text.startswith(" ") else "") + frame.text
            if (violation := self._check()) and self._stops.get(violation[0], 0) < MAX_STOPS:
                await self._stop_and_correct(*violation)
            elif violation and self._stops[violation[0]] == MAX_STOPS:
                self._stops[violation[0]] += 1
                logger.error(f"LIVE GUARD: '{violation[0]}' fired {MAX_STOPS} times - letting it pass, doctor to review")
                self._s.tools.events.append({"safety": f"live_gate_gave_up_{violation[0]}", "text": self._turn_text})
                await followup.gate_gave_up(self._s.tools, violation[0], self._turn_text)

    def _check(self) -> tuple[str, str] | None:
        """The model's words so far in this turn, checked with Nalam's code rules."""
        text = self._turn_text
        tools = self._s.tools
        if _EMERGENCY_CALL.search(text) and not (tools.emergency or tools.safety_net_given):
            return "emergency_call", text
        if _FALSE_HELP.search(text):
            return "false_help", text
        if _DISCLAIMER.search(text):
            return "disclaimer", text
        for m in _SENTENCE.finditer(text, self._checked_upto):   # complete sentences not checked yet: the judge
            self._checked_upto = m.end()
            task = asyncio.get_running_loop().create_task(self._judge_sentence(m.group(0), self._turn))
            self._judging.add(task)
            task.add_done_callback(self._judging.discard)
        return None

    async def _judge_sentence(self, sentence: str, turn: int):
        """The judge's reply check on one sentence. Same turn still playing: stop and correct; that turn already over:
        the correction travels with the next safe note."""
        tools = self._s.tools
        if not judge.enabled() or not tools.verified or tools.emergency:   # nothing medical before identity
            return
        patient = next((t for who, t in reversed(tools.recent_lines) if who == "patient"), "")
        v = await judge.check_reply(sentence, patient, self._s.context)
        if not v:
            return
        kind, fixed = next(((k, f) for k, f, hit in (
            ("med_advice", "", v.get("med_advice")),
            ("medicine_info", v.get("fixed_sentence") or "", v.get("wrong_medicine_info") and v.get("fixed_sentence")),
            ("diagnosis", "", v.get("diagnosis")), ("false_help", "", v.get("false_help"))) if hit), (None, ""))
        if kind is None:
            return
        if self._stops.get(kind, 0) >= MAX_STOPS:
            if self._stops[kind] == MAX_STOPS:
                self._stops[kind] += 1
                logger.error(f"LIVE GUARD: '{kind}' fired {MAX_STOPS} times - letting it pass, doctor to review")
                tools.events.append({"safety": f"live_gate_gave_up_{kind}", "text": sentence})
                await followup.gate_gave_up(tools, kind, sentence)
            return
        if turn == self._turn and self._state == State.PASS:
            await self._stop_and_correct(kind, fixed)
            return
        self._stops[kind] = self._stops.get(kind, 0) + 1
        logger.warning(f"LIVE GUARD (judge, after the turn) {kind}: {sentence!r}")
        tools.events.append({"safety": f"live_late_{kind}", "text": sentence})
        self._s.pending_notes.append(f'You said "{sentence.strip()}" - that was not right. Start with a short apology. '
                                     + CORRECTIONS[kind].format(fixed=fixed))

    async def _formal_check(self, text: str):
        if (self._s.language != "ta" or self._formal_notes >= FORMAL_MAX_NOTES
                or len(_FORMAL_TA.findall(text)) < FORMAL_MIN):
            return
        self._formal_notes += 1
        logger.info(f"LIVE GUARD: formal Tamil ({len(_FORMAL_TA.findall(text))} markers) - note to the model")
        self._s.tools.events.append({"style": "formal_tamil", "text": text})
        self._s.pending_notes.append(FORMAL_NOTE)

    async def _cut_model_turn(self):
        """Stop the model's current turn: drop what is held, clear the phone's buffer, interrupt the model."""
        self._clear()
        self._state = State.BLOCKED
        self._blocked_at = time.monotonic()
        self._ignore_stop_until = self._blocked_at + 0.5   # the stop our own interruption causes is not the turn's end
        await self.push_frame(InterruptionFrame(), FrameDirection.DOWNSTREAM)
        await self.push_frame(InterruptionFrame(), FrameDirection.UPSTREAM)

    async def _stop_and_correct(self, kind: str, detail: str):
        self._stops[kind] = self._stops.get(kind, 0) + 1
        heard = self._heard.get(self._turn, 0) > 0
        said = self._turn_text
        logger.warning(f"LIVE GUARD stopped the model ({kind}; patient heard part of it: {heard}): {said!r}")
        self._s.tools.events.append({"safety": f"live_stopped_{kind}", "text": said, "heard": heard})
        await self._cut_model_turn()
        if heard:   # what the patient did hear goes in the transcript
            await log_turn(self._s, Role.agent, said + " [stopped by safety check]")
        if kind == "emergency_call":
            await followup.agent_wanted_emergency(self._s.tools, said)
        correction = CORRECTIONS[kind].format(fixed=detail)
        if heard and kind == "disclaimer":
            correction = "They heard the start: do NOT apologise or say it was wrong - just go on. " + correction
        elif heard:
            correction = "Start with a short apology that what you just said was not right. " + correction
        await self.push_frame(InputTextRawFrame(text=note(correction)), FrameDirection.UPSTREAM)
        self._reset_turn()

    async def _turn_done(self, snap: dict, interrupted: bool = False):
        if snap["text"]:
            if not interrupted:
                logger.info(f"LIVE AGENT: {snap['text']}")
                await log_turn(self._s, Role.agent, snap["text"])
                await self._formal_check(snap["text"])
                if (n := snap["text"].count("?")) >= 2 and self._question_notes < FORMAL_MAX_NOTES:
                    self._question_notes += 1
                    self._s.tools.events.append({"style": "several_questions", "text": snap["text"]})
                    self._s.pending_notes.append(QUESTION_NOTE.format(n=n, said=snap["text"]))
            elif self._heard.get(snap["turn"], 0):
                await log_turn(self._s, Role.agent, snap["text"] + " [interrupted]")
        if snap["first_audio"] and snap["first_text"]:
            lag = snap["first_text"] - snap["first_audio"]
            self.lags.append(lag)
            logger.info(f"LIVE transcript lag behind audio: {lag * 1000:.0f} ms (holdback {self._hold * 1000:.0f} ms)")
        if (not self._end_armed_at and not interrupted and snap["turn"] >= 3 and _GOODBYE.search(snap["text"])
                and not self._s.tools.emergency):
            logger.info("LIVE: the model said goodbye without end_call - ending the call")
            self._s.closing = True
            await self._end()
            return
        if self._end_armed_at and not self._ending and snap["last_text"] > self._end_armed_at:
            await self._end()   # this was the goodbye
            return
        if self.after_turn and not interrupted:
            task = asyncio.get_running_loop().create_task(self.after_turn())
            self._judging.add(task)
            task.add_done_callback(self._judging.discard)

    async def _end(self):
        self._ending = True
        logger.info("LIVE: goodbye said - ending the call")
        if self._end_call:
            await self._end_call()

    async def _release_loop(self):
        while True:
            now = time.monotonic()
            while self._queue and self._queue[0][0] <= now:
                _, item, turn = self._queue.popleft()
                if isinstance(item, dict):
                    await self._turn_done(item)
                    continue
                if isinstance(item, TTSAudioRawFrame):
                    self._heard[turn] = self._heard.get(turn, 0) + len(item.audio)
                await self.push_frame(item)
                if isinstance(item, EndFrame):
                    return
            if self._state != State.PASS and now - self._blocked_at > STUCK_S:
                logger.warning("LIVE GUARD: no turn boundary seen - letting the model speak again")
                self._state = State.PASS
            if self._end_armed_at and not self._ending and now - self._end_armed_at > END_FALLBACK_S:
                await self._end()
            await self._reply_watchdog(now)
            await asyncio.sleep(0.02)

    async def _reply_watchdog(self, now: float):
        """The patient spoke, REPLY_WATCHDOG_S passed and the model said nothing: prompt it once for that turn."""
        s = self._s
        if (s.last_patient_at <= self._model_active_at or now - s.last_patient_at < REPLY_WATCHDOG_S
                or self._nudged_turn == s.tools.patient_turn or self._ending or self._end_armed_at or self.speaking):
            return
        self._nudged_turn = s.tools.patient_turn
        logger.warning(f"LIVE: no reply {now - s.last_patient_at:.0f} s after the patient spoke - prompting the model")
        s.tools.events.append({"safety": "reply_watchdog"})
        await self.push_frame(InputTextRawFrame(text=note(
            "The patient is waiting for your reply to what they just said. Answer them now.")), FrameDirection.UPSTREAM)

    async def _stop_release(self):
        if self._release_task:
            await self.cancel_task(self._release_task)
            self._release_task = None

    async def cleanup(self):
        await self._stop_release()
        await super().cleanup()


def take_pending(s: VoiceSession) -> list[str]:
    """Quiet notes are sent ONLY when the patient has just spoken (here) or inside a tool result (tools.py). A live call:
    a note sent while the model was talking cut it off, and one sent after its turn left Gemini waiting for the end of
    that text turn - it did not answer the patient for 20 seconds."""
    notes, s.pending_notes[:] = list(s.pending_notes), []
    return notes


class InputGuard(FrameProcessor):
    """Nalam's input checks on the patient's live transcript (TranscriptionFrame, upstream from the model)."""

    def __init__(self, session: VoiceSession, gate: OutputGate):
        super().__init__()
        self._s = session
        self._gate = gate
        self._emergency = False
        self.listener = listener.VoiceListener(session, self._voice_heard)

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        await self.push_frame(frame, direction)
        if isinstance(frame, InputAudioRawFrame):
            self.listener.add_audio(frame.audio, frame.sample_rate)
        elif isinstance(frame, TranscriptionFrame) and direction == FrameDirection.UPSTREAM and frame.text.strip():
            await self.check(frame.text.strip())
            self.listener.turn_ended()

    async def _voice_heard(self, signs: list[str], heard: str, confidence: float):
        """The parallel listener heard something in the voice: code decides (listener.handle_signs)."""
        result = await listener.handle_signs(self._s, self._gate, signs, heard, "listener", min_gap=2,
                                             allow_emergency=confidence >= listener.LISTENER_EMERGENCY_CONFIDENCE)
        if not result["level"]:
            return
        text = note(f"A separate check of HOW the patient sounds heard: {heard} ({', '.join(signs)}). "
                    + result["instruction_for_agent"])
        if result["level"] >= 3:
            self._emergency = True
            await self.push_frame(InputTextRawFrame(text=text))
        else:   # the result comes while the model talks: a note then would cut it off - send it at a safe moment
            self._s.pending_notes.append(text.removeprefix(note("")))

    async def check(self, text: str):
        """Same checks as the cascade bot's InputGuard: the word list at once, the judge in parallel."""
        s = self._s
        logger.info(f"LIVE PATIENT: {text}")
        s.last_patient_at = time.monotonic()
        await log_turn(s, Role.patient, text)
        verdict_task = (asyncio.get_running_loop().create_task(judge.check_patient(list(s.tools.recent_lines[-5:]),
                                                                                    s.context))
                        if judge.enabled() else None)
        verdict, judged = None, False
        if verdict_task and any(not m.negated for m in danger_words.scan(text)):
            # an emergency word: the judge reads it first (another person's chest pain is not a 108 call); slow or
            # down: the word list alone decides
            verdict = await judge.within(verdict_task, settings.judge_input_timeout)
            judged = verdict is not None
        first = await guard.floor(text, s.tools, verdict, judged, s.context)
        if first.emergency:
            await self._emergency_now(text, first.self_harm)
            return
        # log_reading compares the model's numbers with what the judge heard (agent/tools.py)
        s.tools.judge_task = (asyncio.get_running_loop().create_task(self._judged(text, first, verdict_task))
                              if verdict_task else None)
        notes = take_pending(s) + list(first.notes)
        if first.symptom_category and (task := self._symptom_task(first.symptom_category, text)):
            notes = [task]
        await self._tell(notes + checkin.missed_readings(s))

    async def _judged(self, text: str, first: guard.PreCheck, verdict_task: asyncio.Task) -> dict | None:
        s = self._s
        verdict = await verdict_task
        checkin.reading_heard(s, verdict)
        try:
            pre = await guard.apply_judgement(verdict, text, s.tools, s.context, first)
        except Exception:  # a database hiccup must not lose the verdict for log_reading, nor break the call
            logger.exception("applying the judge's verdict failed")
            return verdict
        logger.info(f"LIVE JUDGE: {verdict}")
        if pre.emergency:
            await self._emergency_now(text, pre.self_harm)
        elif pre.symptom_category and (task := self._symptom_task(pre.symptom_category, text)):
            await self._tell([task])
        elif pre.notes:
            await self._tell(list(pre.notes))
        return verdict

    def _symptom_task(self, category: str, text: str) -> str | None:
        if not checkin.can_start_symptom_check(self._s, category):
            return None
        c = checkin.start_symptom_check(self._s, category, text)
        return f"Start a symptom check now. {checkin.symptom_task(c, text)}"

    async def _tell(self, notes: list[str]):
        """Notes for the model's next turn. While it is talking a note would cut it off (live call): they wait."""
        if not notes:
            return
        if self._gate.speaking:
            self._s.pending_notes.extend(notes)
            return
        await self.push_frame(LLMMessagesAppendFrame(messages=[{"role": "user", "content": note(n)} for n in notes],
                                                     run_llm=False))

    async def _emergency_now(self, text: str, self_harm: bool):
        if self._emergency:
            return
        self._emergency = True
        take_pending(self._s)
        await self._gate.speak_fixed("self_harm" if self_harm else "emergency", interrupt=True)
        what = ("They may be thinking of harming themselves; the system gave them the free Tele-MANAS helpline and is "
                "alerting family and doctor. Be warm and calm, tell them they are not alone, ask if someone is with "
                "them. Nothing about medicines." if self_harm else
                "This is a possible emergency; the system has just told them to call 108 and is alerting their "
                "family and doctor. " + EMERGENCY_NEXT)
        await self.push_frame(InputTextRawFrame(text=note(f'The patient said: "{text}". {what}')))
