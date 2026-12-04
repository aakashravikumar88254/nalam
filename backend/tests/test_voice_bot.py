"""The voice bot (app/voice/): Gemini Live speech-to-speech: the output gate holds the model's audio while its words are checked and
stops + corrects it; the input guard runs Nalam's checks on the patient's transcript; the tools are the model's only
knowledge. No network, no credits (the model is not called). Needs the optional s2s extra (google-genai)."""

import asyncio
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("google.genai")

from pipecat.frames.frames import (
    InputTextRawFrame,
    LLMMessagesAppendFrame,
    OutputAudioRawFrame,
    TextType,
    TTSAudioRawFrame,
    TTSStartedFrame,
    TTSStoppedFrame,
    TTSTextFrame,
)
from pipecat.tests.utils import SleepFrame, run_test

from app.voice import texts
from app.voice import fixed_audio as audio
from app.voice.guards import InputGuard, OutputGate
from app import care_plans
from app.safety import assessment
from app.voice.tools import agenda, build_tools

PCM = b"\x00\x01" * 2400   # 0.1 s of 24 kHz audio


def model_turn(text: str, pause: float = 0.0) -> list:
    """What Gemini Live sends for one spoken reply: audio, then (slightly later) its transcript."""
    frames = [TTSStartedFrame(), TTSAudioRawFrame(audio=PCM, sample_rate=24000, num_channels=1)]
    if pause:
        frames.append(SleepFrame(sleep=pause))
    return frames + [TTSTextFrame(text, text_type=TextType.SENTENCE), TTSStoppedFrame()]


async def run_gate(session, frames, hold=0.2):
    gate = OutputGate(session, holdback_s=hold)
    down, up = await run_test(gate, frames_to_send=frames + [SleepFrame(sleep=hold + 0.2)])
    return gate, down, up


def audio_out(frames) -> int:
    return sum(len(f.audio) for f in frames if isinstance(f, OutputAudioRawFrame))


# ---------- output gate ----------

async def test_clean_reply_is_played_after_the_holdback(voice_session):
    voice_session.tools.verified = True
    _, down, up = await run_gate(voice_session, model_turn("இன்னைக்கு எப்படி இருக்கீங்க?"))
    assert audio_out(down) == len(PCM) and not any(isinstance(f, InputTextRawFrame) for f in up)


async def test_wrong_food_timing_is_never_heard_and_corrected(voice_session, judge_says):
    s = voice_session
    s.tools.verified = True
    judge_says(reply={"wrong_medicine_info": True, "fixed_sentence": "எப்ப வேணும்னாலும் போடலாம், சாப்பாட்டுக்கு முன்னாடியோ அப்புறமோ."})
    _, down, up = await run_gate(s, model_turn("உங்க Amlodipine காலைல வெறும் வயித்துல போடணும்."))
    assert audio_out(down) == 0                                      # dropped during the holdback: never heard
    fix = next(f for f in up if isinstance(f, InputTextRawFrame))
    assert "SYSTEM NOTE" in fix.text and "முன்னாடியோ அப்புறமோ" in fix.text and "apology" not in fix.text
    assert any(e.get("safety") == "live_stopped_medicine_info" for e in s.tools.events)


async def test_without_holdback_the_start_is_heard_so_it_apologises(voice_session, judge_says):
    s = voice_session
    s.tools.verified = True
    judge_says(reply={"wrong_medicine_info": True, "fixed_sentence": "எப்ப வேணும்னாலும் போடலாம், சாப்பாட்டுக்கு முன்னாடியோ அப்புறமோ."})
    _, down, up = await run_gate(s, model_turn("உங்க Amlodipine காலைல வெறும் வயித்துல போடணும்.", pause=0.1), hold=0.0)
    assert audio_out(down) == len(PCM)                               # the start was already played
    assert "apology" in next(f for f in up if isinstance(f, InputTextRawFrame)).text


async def test_model_cannot_send_the_patient_to_108_itself(voice_session):
    s = voice_session
    s.tools.verified = True
    _, down, up = await run_gate(s, model_turn("உடனே 108-க்கு கால் பண்ணுங்க."))
    assert audio_out(down) == 0 and any(isinstance(f, InputTextRawFrame) for f in up)
    s.tools.safety_net_given = True                                  # code already gave the 108 sentence
    _, down, _ = await run_gate(s, model_turn("ஆமா, உடனே 108-க்கு கால் பண்ணுங்க."))
    assert audio_out(down) == len(PCM)


async def test_medicine_advice_is_stopped(voice_session, judge_says):
    voice_session.tools.verified = True
    judge_says(reply={"med_advice": True})
    _, down, up = await run_gate(voice_session, model_turn("You can stop the tablet for two days."))
    assert audio_out(down) == 0
    assert "create_doctor_ticket" in next(f for f in up if isinstance(f, InputTextRawFrame)).text


async def test_fixed_sentence_plays_from_the_recording(voice_session, monkeypatch):
    monkeypatch.setattr(audio, "load", lambda key, lang: PCM * 3)
    gate = OutputGate(voice_session, holdback_s=0.2)
    await gate.speak_fixed("safety_net")                             # queued as is, released at once
    assert sum(len(f.audio) for _, f, _ in gate._queue) == len(PCM) * 3


# ---------- input guard ----------

class FakeGate:
    speaking = False

    def __init__(self):
        self.said = []

    async def speak_fixed(self, key, interrupt=False):
        self.said.append((key, interrupt))


def guard_with_capture(session):
    gate = FakeGate()
    g = InputGuard(session, gate)
    pushed = []

    async def capture(frame, direction=None):
        pushed.append(frame)
    g.push_frame = capture
    return g, gate, pushed


async def test_emergency_in_the_patients_words_plays_the_fixed_sentence(voice_session):
    voice_session.tools.verified = True
    g, gate, pushed = guard_with_capture(voice_session)
    await g.check("எனக்கு நெஞ்சு வலிக்குது")
    assert gate.said == [("emergency", True)] and voice_session.tools.emergency
    assert any(isinstance(f, InputTextRawFrame) and "108" in f.text for f in pushed)


async def test_warning_sign_starts_the_nurse_check_silently(voice_session, judge_says):
    voice_session.tools.verified = True
    judge_says(patient={"signs": [{"id": "low_sugar_signs", "said": "கை நடுங்குது, வியர்க்குது", "negated": False}]})
    g, gate, pushed = guard_with_capture(voice_session)
    await g.check("கை நடுங்குது, வியர்க்குது")
    await voice_session.tools.judge_task                              # the judge runs alongside the model
    note = next(f for f in pushed if isinstance(f, LLMMessagesAppendFrame))
    assert not note.run_llm and "finish_symptom_check" in note.messages[0]["content"] and not gate.said


# ---------- tools: the model's only knowledge ----------

def spoke(s, text="1950"):
    """The patient said something just now (as LiveInputGuard records it)."""
    import time
    s.tools.patient_turn += 1
    s.last_patient_at = time.monotonic()
    s.tools.recent_lines.append(("patient", text))


async def call(tools, name, **args):
    out = {}

    async def done(result, **_):
        out["result"] = result
    tool = next(t for t in tools if t.name == name)
    await tool.handler(SimpleNamespace(function_name=name, arguments=args, result_callback=done))
    return out["result"]


async def test_no_patient_record_before_identity(voice_session):
    tools = build_tools(voice_session, FakeGate())
    spoke(voice_session)
    assert "error" in await call(tools, "get_patient_record")
    verified = await call(tools, "verify_identity", year_of_birth=1950)
    assert verified["verified"] and "medicines" in verified["patient_record"]   # the record comes with the check
    record = await call(tools, "get_patient_record")
    assert "medicines" in record and "still_open_from_earlier" in record


async def test_symptom_check_through_tools_with_code_outcome(voice_session):
    s = voice_session
    gate = FakeGate()
    tools = build_tools(s, gate)
    spoke(voice_session)
    await call(tools, "verify_identity", year_of_birth=1950)
    r = await call(tools, "log_symptom", description="dizziness when standing up", severity="mild")
    assert "finish_symptom_check" in r["instruction_for_agent"]       # what to ask, like a nurse
    r = await finish(tools, how_bad="moderate", happening_now=True, red_flags_present=[])
    assert r["level"] == 2 and "own words" in r["instruction_for_agent"]   # 108 sentence only if severe/worse


async def test_end_call_arms_the_hang_up(voice_session):
    armed = []
    gate = SimpleNamespace(arm_end=lambda: armed.append(True))
    await call(build_tools(voice_session, gate), "end_call")
    assert armed and voice_session.closing


def test_recordings_must_match_the_current_text(tmp_path, monkeypatch):
    monkeypatch.setattr(audio, "AUDIO_DIR", tmp_path)
    (tmp_path / "safety_net_ta.pcm").write_bytes(PCM)
    (tmp_path / "safety_net_ta.txt").write_text("old wording")
    assert audio.load("safety_net", "ta") is None                    # changed text -> not the old recording
    (tmp_path / "safety_net_ta.txt").write_text(texts.SAFETY_NET["ta"])
    assert audio.load("safety_net", "ta") == PCM


# ---------- how the patient sounds (safety/voice_tone.py): heard by the model, decided by code ----------

def test_voice_tone_rules():
    from app.safety import voice_tone as vt
    assert vt.decide([], {}, []).level == 0
    first = vt.decide(["breathless"], {}, [], turn=3)
    assert first.level == 2 and "breathe" in first.ask                 # serious: doctor told now + one question
    assert vt.decide(["breathless"], {"breathless": 3}, [], turn=4, heard_turns={"breathless": {3, 4}}).level == 2
    assert vt.decide(["breathless"], {"breathless": 3}, [], turn=5,
                     heard_turns={"breathless": {3, 4, 5}}).level == 3     # heard on 2 turns after asking -> emergency
    assert vt.decide(["breathless"], {"breathless": 3}, [], turn=5, min_gap=2,
                     heard_turns={"breathless": {3, 4, 5}}).level == 2     # listener: counted from a turn later
    assert vt.decide(["coughing"], {}, []).level == 1
    usual = [{"signs": ["very_weak_voice"]}, {"signs": ["very_weak_voice"]}]
    assert vt.decide(["very_weak_voice"], {}, usual).level == 0        # how this person usually sounds
    assert vt.decide(["slurred_speech", "coughing"], {}, usual).ask.startswith("Are you finding it hard to speak")


async def test_voice_concern_asks_then_escalates_in_code(voice_session):
    gate = FakeGate()
    tools = build_tools(voice_session, gate)
    r = await call(tools, "report_voice_concern", signs=["breathless"], what_you_heard="gasping between words")
    assert r["level"] == 2 and "hard to breathe" in r["instruction_for_agent"] and not gate.said
    voice_session.tools.patient_turn += 1                                 # they answered, still gasping
    r = await call(tools, "report_voice_concern", signs=["breathless"], what_you_heard="still gasping")
    assert r["level"] == 2 and not gate.said            # once after asking is not enough (a garbled word on a bad line)
    voice_session.tools.patient_turn += 1                                 # and again on the next turn
    r = await call(tools, "report_voice_concern", signs=["breathless"], what_you_heard="still gasping")
    assert r["level"] == 3 and gate.said == [("emergency", False)] and voice_session.tools.emergency


async def test_end_call_first_asks_about_what_is_still_open(voice_session):
    armed = []
    tools = build_tools(voice_session, SimpleNamespace(arm_end=lambda: armed.append(True)))
    voice_session.memory_refs["S1"] = ["11111111-1111-1111-1111-111111111111"]
    r = await call(tools, "end_call", voice_today=[])
    assert r["ok"] is False and "S1" in r["instruction_for_agent"] and not armed
    r = await call(tools, "end_call", voice_today=[], voice_note="calm")   # only once: then the call may end
    assert r["ok"] and armed


async def test_markdown_is_not_spoken_or_logged(voice_session):
    voice_session.tools.verified = True
    _, _, _ = await run_gate(voice_session, model_turn("** ** **") + model_turn("சரிங்க **அம்மா**."))
    assert "*" not in " ".join(t for who, t in voice_session.tools.recent_lines)


def test_transcription_is_pinned_to_the_call_language(voice_session):
    from app.voice.bot import transcription_config
    voice_session.context["prescriptions"] = [{"drug": "Amlodipine"}]
    c = transcription_config(voice_session)
    assert c.language_codes == ["ta-IN", "en-IN"] and "Amlodipine" in c.custom_vocabulary


@pytest.mark.readback   # the shared tool's own read-back check is on: the bot's confirmation must be enough
@pytest.mark.parametrize("voice_session", [["Type 2 diabetes", "Hypertension"]], indirect=True)
async def test_reading_is_read_back_before_it_is_saved(voice_session):
    tools = build_tools(voice_session, FakeGate())
    spoke(voice_session)
    await call(tools, "verify_identity", year_of_birth=1950)
    r = await call(tools, "log_reading", kind="bp", value=120, value2=80)
    assert r["saved"] is False and "patient_confirmed" in r["instruction_for_agent"]
    spoke(voice_session, "இல்ல, சாப்பிடறதுக்கு முன்னாடி")                      # not a yes: the model's claim is refused
    r = await call(tools, "log_reading", kind="bp", value=120, value2=80, patient_confirmed=True)
    assert r["saved"] is False
    spoke(voice_session, "ஆமாம்")
    r = await call(tools, "log_reading", kind="bp", value=120, value2=80, patient_confirmed=True)
    assert r["saved"] is False and "120 or 170" in r["instruction_for_agent"]        # இருபது / எழுபது sound alike
    r = await call(tools, "log_reading", kind="bp", value=120, value2=80, patient_confirmed=True, tens_checked=True)
    assert r["saved"] is True
    r = await call(tools, "log_reading", kind="sugar", value=98, context="fasting", patient_confirmed=True)
    assert r["saved"] is True                                                        # nothing that sounds alike


async def test_the_correct_any_time_answer_is_not_stopped(voice_session):
    s = voice_session
    s.context["prescriptions"] = [{"drug": "Amlodipine", "food": "any"}]
    _, down, up = await run_gate(s, model_turn("Amlodipine மாத்திரையை சாப்பாட்டுக்கு முன்னாடியோ அப்புறமோ எடுத்துக்கலாம்."))
    assert audio_out(down) == len(PCM) and not any(isinstance(f, InputTextRawFrame) for f in up)


async def test_the_gate_never_loops_on_one_rule(voice_session, judge_says):
    s = voice_session
    s.tools.verified = True
    judge_says(reply={"wrong_medicine_info": True, "fixed_sentence": "எப்ப வேணும்னாலும் போடலாம்."})
    wrong = model_turn("Amlodipine வெறும் வயித்துல போடணும்.") + [SleepFrame(sleep=0.6)]   # the model's next turn
    _, _, up = await run_gate(s, wrong * 7)   # a stopped turn swallows the next one in this fast test
    assert sum(isinstance(f, InputTextRawFrame) for f in up) == 3                # MAX_STOPS, then the doctor reviews
    assert any(e.get("safety") == "live_gate_gave_up_medicine_info" for e in s.tools.events)


async def test_listener_alone_never_sends_to_108_unless_confident(voice_session):
    from app.voice import listener
    gate = FakeGate()
    s = voice_session
    r = await listener.handle_signs(s, gate, ["slurred_speech"], "words run together", "listener", min_gap=2)
    assert r["level"] == 2 and not gate.said
    s.tools.patient_turn += 2
    r = await listener.handle_signs(s, gate, ["slurred_speech"], "still slurred", "listener", min_gap=2)
    assert r["level"] == 2 and not gate.said                            # heard on one turn after asking: not yet
    s.tools.patient_turn += 1
    r = await listener.handle_signs(s, gate, ["slurred_speech"], "still slurred", "listener", min_gap=2,
                                    allow_emergency=False)
    assert r["level"] == 2 and not gate.said                            # not confident enough for an emergency
    r = await listener.handle_signs(s, gate, ["slurred_speech"], "still slurred", "listener", min_gap=2)
    assert r["level"] == 3 and gate.said == [("emergency", True)] and "NEVER say that help" in r["instruction_for_agent"]


async def test_no_false_promise_that_help_is_coming(voice_session):
    s = voice_session
    s.tools.emergency = s.tools.safety_net_given = True
    _, down, up = await run_gate(s, model_turn("கவலைப்படாதீங்கம்மா, உதவி வந்துட்டே இருக்கு."))
    assert audio_out(down) == 0 and "nobody is sent" in next(f for f in up if isinstance(f, InputTextRawFrame)).text


def test_listener_only_sends_the_patients_speech():
    from app.voice import listener
    loud = (np.sin(np.arange(1600) / 3) * 5000).astype(np.int16).tobytes()   # 0.2 s of voice
    quiet = bytes(3200)                                                        # 0.2 s of silence
    assert len(listener.speech_only(quiet + loud + quiet, 8000)) == len(loud)
    assert listener.parse('```json {"signs": ["breathless"], "confidence": 0.9} ```')["signs"] == ["breathless"]


def test_what_earlier_calls_taught_becomes_how_to_talk():
    from app.voice.tools import how_to_talk
    rules = how_to_talk({"care_notes": ["Lives alone", "Has hearing difficulty"], "voice_history": []})
    assert any("SLOWLY" in r for r in rules) and any("neighbour" in r for r in rules)
    assert how_to_talk({"care_notes": [], "voice_history": [{"talk_style": "asked to repeat twice"}]})
    assert any("that person" in r for r in how_to_talk({"care_notes": ["Daughter checks the sugar"], "voice_history": []}))
    assert how_to_talk({"care_notes": ["Likes Tamil film songs"], "voice_history": []}) == []
    once = {"care_notes": [], "voice_history": [{"talk_style": "preferred short questions"}]}
    assert how_to_talk(once) == []                                    # one call can be a bad line: needs 2 calls
    once["voice_history"].append({"talk_style": "short questions worked best"})
    assert any("very short and simple" in r for r in how_to_talk(once))


def test_profile_answer_is_checked():
    from app.agent.followup import parse_profile
    assert parse_profile('```json {"profile": ["Lives alone", " Daughter visits on Sundays "]} ```') == [
        "Lives alone", "Daughter visits on Sundays"]
    assert parse_profile('{"profile": []}') is None and parse_profile("sorry") is None
    assert len(parse_profile('{"profile": ' + str([f"note {i}" for i in range(9)]).replace("'", '"') + "}")) == 6


async def test_disclaimer_is_stopped(voice_session):
    _, down, up = await run_gate(voice_session, model_turn("இது மருத்துவ ஆலோசனை அல்ல, மருத்துவரை அணுகவும்."))
    assert audio_out(down) == 0
    assert "clinic line" in next(f for f in up if isinstance(f, InputTextRawFrame)).text


async def test_formal_tamil_gets_a_quiet_note(voice_session):
    voice_session.language = "ta"
    _, down, up = await run_gate(voice_session, model_turn("நீங்கள் மாத்திரை சாப்பிட வேண்டும். அது நல்லது ஆகும்."))
    assert audio_out(down) == len(PCM)                                # still played: style, not safety
    assert any("formal Tamil" in n for n in voice_session.pending_notes)
    voice_session.pending_notes.clear()
    await run_gate(voice_session, model_turn("சரிங்கம்மா, மாத்திரை போட்டீங்களா?"))
    assert not voice_session.pending_notes


async def test_queued_notes_go_out_only_after_the_patient_speaks(voice_session):
    # Live call: notes sent while the model talked cut it off, and left Gemini silent for 20 s.
    voice_session.tools.verified = True
    voice_session.pending_notes.append("Only your first question reached the patient")
    g, _, pushed = guard_with_capture(voice_session)
    await g.check("சரிங்க")
    sent = [m["content"] for f in pushed if isinstance(f, LLMMessagesAppendFrame) for m in f.messages]
    assert any("first question" in t and "SYSTEM NOTE" in t for t in sent) and not voice_session.pending_notes


async def test_identity_needs_the_patients_own_words(voice_session, monkeypatch):
    # Simulated call: before anyone spoke, the model "verified" the patient with the example year of the tool.
    # Live call: transcript 1982 vs model 1952 - three quick tries locked the patient out.
    from app.voice import tools as live_tools
    monkeypatch.setattr(live_tools, "TRANSCRIPT_WAIT_S", 0.2)
    s = voice_session
    tools = build_tools(s, FakeGate())
    assert (await call(tools, "verify_identity", year_of_birth=1950)).get("saved") is False      # nobody spoke
    spoke(s, "1980")
    r = await call(tools, "verify_identity", year_of_birth=1950)                                  # sound-alike years
    assert r["verified"] is False and "'1950 or 1980?'" in r["instruction_for_agent"]
    assert "Already tried" in (await call(tools, "verify_identity", year_of_birth=1980))["error"]  # one try per answer
    spoke(s, "1950")
    assert (await call(tools, "verify_identity", year_of_birth=1950))["verified"] is True


async def test_goodbye_without_end_call_still_hangs_up(voice_session):
    ended = []

    async def end():
        ended.append(True)
    gate = OutputGate(voice_session, end_call=end, holdback_s=0.0)
    frames = model_turn("வணக்கம்.") + model_turn("சரிங்க.") + model_turn("சரிங்க அம்மா, நாளைக்கு பேசலாம். நன்றி!")
    await run_test(gate, frames_to_send=frames + [SleepFrame(sleep=0.3)])
    assert ended


@pytest.mark.parametrize("voice_session", [["Type 2 diabetes", "Hypertension"]], indirect=True)
async def test_bp_numbers_too_close_are_read_again(voice_session):
    tools = build_tools(voice_session, FakeGate())
    spoke(voice_session, "1950")
    await call(tools, "verify_identity", year_of_birth=1950)
    spoke(voice_session, "ஆமாம்")
    r = await call(tools, "log_reading", kind="bp", value=100, value2=98, patient_confirmed=True)
    assert r["saved"] is False and "very close" in r["instruction_for_agent"]       # live call: 100/98 was saved
    r = await call(tools, "log_reading", kind="bp", value=130, value2=98, patient_confirmed=True, gap_checked=True)
    assert r["saved"] is True


async def test_warning_signs_asked_are_remembered_across_tries(voice_session):
    s = voice_session
    tools = build_tools(s, FakeGate())
    spoke(s, "1950")
    await call(tools, "verify_identity", year_of_birth=1950)
    spoke(s, "தலை சுத்துது")
    await call(tools, "log_symptom", description="dizziness when standing up", severity="mild")
    spoke(s, "இல்ல")
    r = await call(tools, "finish_symptom_check", how_bad="mild", happening_now=False,
                   red_flags_asked=["chest_pain", "breathless"], red_flags_present=[])
    assert r.get("done") is False
    spoke(s, "இல்ல")
    r = await call(tools, "finish_symptom_check", how_bad="mild", happening_now=False,
                   red_flags_asked=["fainted", "stroke_signs", "cannot_stand"], red_flags_present=[])
    assert "level" in r                                                             # chest pain not asked twice


def test_audio_leaves_the_gate_at_speaking_pace(voice_session):
    # Live call: Gemini sent a turn several times faster than speech; released on arrival it all sat in the phone's
    # buffer, so a stopped sentence was still heard. 1 s of audio arriving at once is released over about 1 s.
    gate = OutputGate(voice_session, holdback_s=0.6)
    rels = [gate._enqueue(TTSAudioRawFrame(audio=PCM, sample_rate=24000, num_channels=1), 1, 100.0, 0.6)
            for _ in range(10)]
    assert rels[0] == pytest.approx(100.6) and rels[-1] == pytest.approx(100.6 + 0.9 - 0.25)
    assert rels == sorted(rels)


async def test_code_keeps_the_agenda(voice_session):
    """The live model has no stages: code works out what is still to ask, sends the next item with every tool result,
    and end_call refuses once while items are open."""
    from app.voice.tools import agenda
    s = voice_session
    s.context["prescriptions"] = []          # only the care plan's sugar reading is due
    armed = []
    tools = build_tools(s, SimpleNamespace(arm_end=lambda: armed.append(True)))
    spoke(s, "1950")
    await call(tools, "verify_identity", year_of_birth=1950)
    assert [i for i, _ in agenda(s)] == ["reading:sugar", "feel", "doubts"]
    assert "reading:sugar" in (await call(tools, "get_patient_record"))["next_on_agenda"]
    r = await call(tools, "end_call", voice_today=[])
    assert r["ok"] is False and "sugar" in r["instruction_for_agent"] and not armed
    spoke(s, "இன்னைக்கு பார்க்கல")
    for item in ("reading:sugar", "feel", "doubts"):
        assert (await call(tools, "agenda_item_done", id=item, why="asked"))["ok"]
    assert agenda(s) == []
    assert (await call(tools, "end_call", voice_today=[]))["ok"] and armed

    s.direction = "inbound"                  # the hotline is about their questions: no agenda
    s.agenda_skipped.clear()
    assert agenda(s) == []


def test_same_complaint_on_different_days_is_asked_once(voice_session):
    from app.voice.checkin import symptom_groups as _symptom_groups
    voice_session.context["open_symptoms"] = [
        {"id": "a", "symptom": "headache", "category": None, "status": "open", "reported_at": "28 Nov 2026, 11:24 AM"},
        {"id": "b", "symptom": "Headache.", "category": None, "status": "open", "reported_at": "03 Dec 2026, 05:34 PM"},
        {"id": "c", "symptom": "தலை சுத்துது", "category": "dizziness", "status": "open", "reported_at": "28 Nov 2026"},
        {"id": "d", "symptom": "dizzy", "category": "dizziness", "status": "open", "reported_at": "03 Dec 2026"}]
    assert [[x["id"] for x in g] for g in _symptom_groups(voice_session)] == [["a", "b"], ["c", "d"]]


async def test_a_sign_the_symptom_check_found_is_not_raised_again(voice_session):
    from app.agent import guard
    s = voice_session
    s.tools.verified = True
    s.tools.events.append({"safety": "assessment", "category": "other:x", "red_flags": ["chest_pain"]})
    verdict = {"signs": [{"id": "chest_pain", "said": "ஆமா, வலிக்குது", "negated": False}]}
    pre = await guard.apply_judgement(verdict, "யாருமே இல்லையே", s.tools, s.context)   # their NEXT words
    assert not pre.emergency and not any(e.get("safety") == "danger_sign" for e in s.tools.events)


async def test_slow_speaker_gets_a_longer_wait_after_the_turn(voice_session):
    from app.voice import adapt
    from app.voice.bot import silence_ms
    s = voice_session
    s.tools.verified = True
    r = await call(build_tools(s, FakeGate()), "needs_more_time")
    assert r["ok"] and s.context["adaptations"]["more_time"] and s.wait_ms_pending == adapt.LIVE_SLOW_SILENCE_MS
    assert silence_ms(s) == adapt.LIVE_SLOW_SILENCE_MS                 # later calls start with the longer wait
    applied = []

    async def after_turn():
        applied.append(s.wait_ms_pending)
    gate = OutputGate(s, holdback_s=0.0)
    gate.after_turn = after_turn
    await run_test(gate, frames_to_send=model_turn("சரிங்க.") + [SleepFrame(sleep=0.2)])
    assert applied == [adapt.LIVE_SLOW_SILENCE_MS]                     # applied once the reply was played


async def test_two_questions_are_both_heard_and_the_model_is_told(voice_session):
    """Cutting after the first "?" dropped the real question after an empathetic echo (browser call)."""
    voice_session.tools.verified = True
    _, down, _ = await run_gate(voice_session, model_turn("அச்சச்சோ, தலை வலிக்குதா? எப்ப இருந்து வலிக்குது?"))
    assert audio_out(down) == len(PCM)                                  # nothing dropped
    assert any("ONE question" in n for n in voice_session.pending_notes)


async def _checking(s, gate, description="dizziness when standing up"):
    s.symptom_check, s.checked_categories, s.checked_said = {}, set(), set()
    tools = build_tools(s, gate)
    spoke(s)
    await call(tools, "verify_identity", year_of_birth=1950)
    r = await call(tools, "log_symptom", description=description, severity="mild")
    assert "finish_symptom_check" in r["instruction_for_agent"]
    return tools


async def finish(tools, **args):
    """finish_symptom_check until code has handed out every warning-sign question (one per call)."""
    for _ in range(4):
        r = await call(tools, "finish_symptom_check", **args)
        if r.get("done") is not False:
            return r
    raise AssertionError("the symptom check never finished")


async def test_warning_signs_are_handed_out_one_at_a_time(voice_session):
    """A browser call: given every warning-sign group at once, the model asked one, claimed it had asked both and
    finished. Now code hands out the next question itself and counts only what it handed out."""
    s = voice_session
    tools = await _checking(s, FakeGate())
    groups = assessment.red_flag_groups(assessment.checklist(care_plans.plan_of(s.context), s.symptom_check["category"]))
    assert len(groups) == 2
    r = await call(tools, "finish_symptom_check", how_bad="mild", happening_now=False, red_flags_present=[])
    assert r["done"] is False and "ONLY this" in r["instruction_for_agent"]
    assert all(k in r["instruction_for_agent"] for k in groups[1])           # the second group, now
    r = await call(tools, "finish_symptom_check", red_flags_present=[])       # how bad was given on the first call
    assert r["level"] == 1


async def test_symptom_check_outcomes_are_decided_by_code(voice_session):
    """A red flag -> the fixed 108 sentence (played by code) and the emergency; severe -> the 'when to call 108'
    sentence; mild -> the doctor's report only. The model reports answers; it never decides."""
    s = voice_session
    gate = FakeGate()
    tools = await _checking(s, gate)
    r = await finish(tools, how_bad="mild", happening_now=False, red_flags_present=[])
    assert r["level"] == 1 and gate.said == []                                          # no 108 for a mild symptom
    tools = await _checking(s, gate, "pain in the knee")
    r = await finish(tools, how_bad="severe", happening_now=True, red_flags_present=[])
    assert r["level"] == 2 and gate.said == [("safety_net", False)]
    tools = await _checking(s, gate, "a cough")
    r = await call(tools, "finish_symptom_check", how_bad="mild", happening_now=True, red_flags_present=["stroke_signs"])
    assert r["done"] is False   # stroke signs weren't asked yet (group 2): not counted, asked next
    tools = await _checking(s, gate, "feeling weak")
    first = assessment.red_flag_groups(assessment.checklist(care_plans.plan_of(s.context),
                                                            s.symptom_check["category"]))[0]
    r = await call(tools, "finish_symptom_check", how_bad="mild", happening_now=True, red_flags_present=[first[0]])
    assert r["level"] == 3 and gate.said[-1] == ("emergency", False) and s.tools.emergency   # at once, no more questions


async def test_how_they_feel_and_doubts_close_once_asked_and_answered(voice_session):
    from app.voice.tools import agenda
    s = voice_session
    s.context["prescriptions"] = []
    tools = build_tools(s, FakeGate())
    spoke(s, "1950")
    await call(tools, "verify_identity", year_of_birth=1950)
    assert (await call(tools, "agenda_item_done", id="ask their sugar", why="not today"))["ok"] is False
    first_item = agenda(s)[0][1]
    assert (await call(tools, "agenda_item_done", id=first_item, why="not checked today"))["ok"]  # the text works too
    r = await call(tools, "get_patient_record")
    assert "feel" in r["next_on_agenda"]                       # handed to the model...
    spoke(s, "நல்லா இருக்கேன்")                                 # ...and they answered
    assert "feel" not in [i for i, _ in agenda(s)]


@pytest.mark.parametrize("voice_session", [["Heart failure"]], indirect=True)
async def test_worrying_answer_to_the_doctors_question_starts_a_check(voice_session):
    """'More pillows than usual' means the plan's warning sign: checked like a nurse, not filed away."""
    s = voice_session
    tools = build_tools(s, FakeGate())
    spoke(s)
    await call(tools, "verify_identity", year_of_birth=1950)
    spoke(s, "நேத்து மூணு தலையணை வச்சு தூங்கினேன்")
    r = await call(tools, "record_answer", id="pillows", answer="three pillows, more than usual", concern=True)
    assert r["saved"] and "symptom check" in r["instruction_for_agent"] and "pillows" in s.answered_questions
    assert "question:pillows" not in [i for i, _ in agenda(s)]


@pytest.mark.parametrize("voice_session", [["Type 2 diabetes", "Hypertension"]], indirect=True)
async def test_a_reading_they_cannot_take_leaves_the_agenda(voice_session):
    s = voice_session
    s.context["prescriptions"] = []
    tools = build_tools(s, FakeGate())
    spoke(s)
    await call(tools, "verify_identity", year_of_birth=1950)
    assert "reading:bp" in [i for i, _ in agenda(s)]
    r = await call(tools, "cannot_measure", kind="bp")
    assert r["saved"] and "reading:bp" not in [i for i, _ in agenda(s)]


@pytest.mark.parametrize("voice_session", [["Type 2 diabetes"]], indirect=True)
async def test_a_reading_the_model_never_saved_is_brought_back_once(voice_session, judge_says):
    # The model can answer a number and never call log_reading: the judge heard it, so code notices.
    s = voice_session
    s.tools.verified = True
    g, _, pushed = guard_with_capture(s)
    tools = build_tools(s, FakeGate())

    async def patient(text, readings=()):
        judge_says(patient={"readings": [{"kind": "sugar", "values": {"value": v}} for v in readings]})
        await g.check(text)
        await s.tools.judge_task
        return [m["content"] for f in pushed if isinstance(f, LLMMessagesAppendFrame) for m in f.messages
                if "NOT saved" in m["content"]]

    await patient("சுகர் 132", [132])
    assert not await patient("ஆமாம்")                          # the yes to the read-back: still time to save it
    told = await patient("மாத்திரை போட்டேன்")                 # answered twice, nothing saved: the model is told
    assert len(told) == 1 and "sugar" in told[0] and "132" in told[0]
    assert len(await patient("சரி")) == 1                      # once only

    pushed.clear()
    await patient("சுகர் 98", [98])
    await patient("ஆமாம்")
    r = await call(tools, "log_reading", kind="sugar", value=98, context="fasting", patient_confirmed=True)
    assert r["saved"]
    await patient("98 தான் சொன்னேன்", [98])                   # saying a saved number again is not a new reading
    await patient("சரி")
    assert not await patient("சரி")


def test_every_language_has_its_greeting_safety_sentences_and_emergency_words():
    # A new language (Telugu, 4 Dec) must be added everywhere: a missing safety sentence would fail mid-emergency.
    import seed_calls
    from app.agent import chat, guard
    from app.models import Language
    from app.safety.danger_words import scan
    from app.voice import bot, checkin, prompt
    langs = {x.value for x in Language}
    for table in (texts.EMERGENCY, texts.SELF_HARM, texts.SAFETY_NET, prompt.GREETING, prompt.LANGUAGE, bot.LANGUAGE,
                  bot.TRANSCRIBE, checkin._DAY_WORDS, guard.EMERGENCY_TEXT, guard.SELF_HARM_TEXT, guard.SAFE_MED_REPLY,
                  guard.LANGUAGE_NAME, chat.GREETING, chat.FALLBACK, seed_calls.LINES):
        assert set(table) == langs
    assert [(m.category, m.negated) for m in scan("నాకు ఛాతీ నొప్పిగా ఉంది")] == [("chest_pain", False)]
    assert scan("ఛాతీ నొప్పి లేదు")[0].negated and guard.detect_language("నమస్కారం") == "te"


async def test_a_stalled_model_is_prompted_once_to_answer(voice_session):
    # Simulated call: after a tool result Gemini never answered; patient and bot sat silent for 200 s.
    import time
    gate = OutputGate(voice_session, holdback_s=0.2)
    up = []

    async def capture(frame, direction=None):
        up.append(frame)
    gate.push_frame = capture
    s = voice_session
    s.tools.patient_turn, s.last_patient_at = 5, time.monotonic() - 3
    await gate._reply_watchdog(time.monotonic())
    assert not up                                                     # 3 s: still the model's time to answer
    s.last_patient_at = time.monotonic() - 11
    await gate._reply_watchdog(time.monotonic())
    await gate._reply_watchdog(time.monotonic())
    assert len(up) == 1 and "waiting for your reply" in up[0].text   # prompted once for that turn
    gate._model_active_at = time.monotonic()                          # it answered; the patient speaks again later
    s.tools.patient_turn, s.last_patient_at = 6, time.monotonic() - 11
    await gate._reply_watchdog(time.monotonic())
    assert len(up) == 1                                               # the model spoke after that: nothing to do


async def test_a_misheard_year_in_words_is_asked_digit_by_digit(voice_session, monkeypatch):
    # Simulated calls: "ஐம்பத்திரண்டு" (fifty-two) was heard as 1982 on every try and the patient was locked out.
    from app.voice import tools as live_tools
    monkeypatch.setattr(live_tools, "TRANSCRIPT_WAIT_S", 0.2)
    s = voice_session                                               # Tamil, born 1950
    tools = build_tools(s, FakeGate())
    spoke(s, "ஆயிரத்து தொள்ளாயிரத்து ஐம்பது")
    r = await call(tools, "verify_identity", year_of_birth=1980)
    assert r["verified"] is False and "one digit at a time" in r["instruction_for_agent"]
    assert "1950" not in r["instruction_for_agent"]                 # the right year is never given away
    spoke(s, "1980")                                                # what the transcript made of the words
    s.last_patient_at -= 14                                         # ... 14 s ago, before the digits
    late = asyncio.get_running_loop().call_later(0.1, spoke, s, "1 9 5 0")   # the digits' transcript arrives late
    assert (await call(tools, "verify_identity", year_of_birth=1950))["verified"] is True   # not overruled by "1980"
    late.cancel()
