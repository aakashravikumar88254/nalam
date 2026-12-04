"""Tools for the live model - its ONLY source of knowledge and the only way it records anything.

They reuse Nalam's code: agent/tools.py (identity, readings with threshold checks + alerts, tablets, clinic guide RAG,
doctor tickets - medical tools refuse until identity is verified), the nurse-style symptom check with outcomes decided
in code (voice/checkin.py), and memory from earlier calls (agent/followup.py)."""

import asyncio
import re
import time
import uuid

from loguru import logger
from pipecat.adapters.llm.schemas.function_schema import FunctionSchema
from pipecat.services.llm_service import FunctionCallParams

from app.agent import followup
from app import care_plans
from app.agent.tools import TOOL_SPECS, log_reading_spec, run_tool
from app.safety import voice_tone
from app.voice import adapt, checkin, listener
from app.voice.session import VoiceSession

VOICE_SIGNS = list(voice_tone.SIGNS)


def _shared(name: str, handler) -> FunctionSchema:
    spec = TOOL_SPECS[name]["function"]
    return FunctionSchema(name=spec["name"], description=spec["description"], properties=spec["parameters"]["properties"],
                          required=spec["parameters"].get("required", []), handler=handler)


# (what the notes / earlier talk styles say, the instruction, from talk styles: needed on this many calls)
# Facts the patient stated (care notes) count at once; a talk style seen on one call can be a bad line, so most need 2.
_TALK_RULES = [
    (re.compile(r"hear|deaf|காது|repeat|slow", re.I), 1,
     "Hearing is difficult for them: speak SLOWLY and clearly, very short sentences (5-8 words), one thing at a time; "
     "if they don't catch it, say it again with simpler words."),
    (re.compile(r"lives? alone|alone|தனியா", re.I), 99,
     "They live alone: in any emergency ask them to call 108 or a neighbour themselves."),
    (re.compile(r"forget|memory|confus|mix(?:es|ed)? up (?:the )?(?:numbers|tablets)|மறதி|மறந்து", re.I), 2,
     "Memory or numbers are hard for them: ask for one number at a time and read it back slowly; name medicines by "
     "the time of day they take them."),
    (re.compile(r"(?:daughter|son|wife|husband|grand\w*|caregiver|neighbou?r|மகள்|மகன்)\b.{0,40}"
                r"(?:help|reading|check|measur|medicine|tablet|manag|gives)", re.I), 99,
     "Someone helps them (see about_this_person): if they don't know a reading or a dose, ask whether that person "
     "can tell you."),
    (re.compile(r"no (?:bp|blood pressure) (?:machine|monitor)|(?:doesn'?t|does not|don'?t) have a (?:bp|blood "
                r"pressure) (?:machine|monitor)", re.I), 99,
     "They have no BP machine: don't ask for today's BP; ask only if it was checked somewhere recently."),
    (re.compile(r"no (?:glucometer|sugar machine)|(?:doesn'?t|does not|don'?t) have a (?:glucometer|sugar "
                r"machine)", re.I), 99,
     "They have no glucometer: don't ask for today's sugar; ask only if it was checked somewhere recently."),
    (re.compile(r"eyesight|vision|can'?t see|cataract|கண் தெரியல", re.I), 99,
     "Their eyesight is poor: name tablets by when they take them and what they are for, not by colour or shape."),
    (re.compile(r"english words|tanglish|mixe[sd] english", re.I), 2,
     "They mix English words: everyday English words (sugar, BP, tablet, morning) are fine with them."),
    (re.compile(r"short (?:questions|sentences)|simple (?:questions|words)|one (?:thing|question) at a time", re.I), 2,
     "Keep every question very short and simple."),
    (re.compile(r"talkative|talks a lot|long stories|likes to chat|chats", re.I), 2,
     "They enjoy talking: listen kindly for a sentence or two, then gently bring it back to the check-in."),
]


def how_to_talk(ctx: dict) -> list[str]:
    """Code turns what earlier calls taught us into plain instructions (the model did not adapt by itself: with
    'Has hearing difficulty' in the record it spoke as fast and as long as to anyone)."""
    notes = " ".join(ctx.get("care_notes") or [])
    styles = [v.get("talk_style", "") for v in ctx.get("voice_history") or [] if v.get("talk_style")]
    out = []
    for rx, calls_needed, rule in _TALK_RULES:
        if rx.search(notes) or sum(bool(rx.search(st)) for st in styles) >= calls_needed:
            out.append(rule)
    return out


def patient_record(s: VoiceSession) -> dict:
    """What a nurse would have in front of her, built by code from the database (with refs for follow-up tools)."""
    ctx = s.context
    still_open = []
    for i, group in enumerate(checkin.symptom_groups(s), 1):
        s.memory_refs[f"S{i}"] = [sym["id"] for sym in group]
        still_open.append({"ref": f"S{i}", "they_said": [sym["symptom"] for sym in group],
                           "say_the_day_as": checkin.say_the_day(group[0]["reported_at"], s.language),
                           "was_getting_better": all(sym["status"] == "better" for sym in group)})
    replies = []
    for i, r in enumerate(ctx.get("doctor_replies_not_told", []), 1):
        if r["id"] not in s.followed_up:
            s.memory_refs[f"R{i}"] = r["id"]
            replies.append({"ref": f"R{i}", "they_asked": r["question"], "doctor_replied": r["doctor_reply"]})
    doses = []
    for slot, day in s.dose_slots_to_ask():
        meds = [f"{p['drug']} ({p['tablet_looks_like']})" for p in ctx["prescriptions"] if slot in p["when"]]
        doses.append(f"{day}'s {slot}: {', '.join(meds)}")
    return {
        "how_to_talk_with_them": how_to_talk(ctx) + ([n] if (n := adapt.style_note(ctx.get("adaptations"))) else [])
                                 or "as usual",
        "how_to_address_them": s.address,
        "medicines": [{"drug": m["drug"], "dose": m["dose"], "when": m["when"], "food": m["food"],
                       "looks_like": m["tablet_looks_like"], "for": m["purpose"], "instructions": m["instructions"]}
                      for m in ctx["prescriptions"]],
        "agenda": [what for _, what in agenda(s)] or "nothing left: ask how they feel, then any doubts",
        "doses_to_ask_about": doses or "none due yet",
        "readings_to_ask": readings_to_ask(s) or "none",
        "doctor_questions": [{"id": q.id, "find_out": q.ask, **({"concern_if": q.concern_if} if q.concern_if else {})}
                             for q in care_plans.plan_of(s.context).questions if q.id not in s.answered_questions],
        "note": "Ask only about the doses listed: later doses today are not due yet.",
        "doctor_instructions": ctx["doctor_rules"]["instructions"],
        "recent_readings": ctx["last_7_days_readings"][:3],
        "still_open_from_earlier": still_open,
        "doctor_replies_not_told": replies,
        "recently_missed_doses": ctx.get("missed_doses_recent", []),
        "about_this_person": ctx.get("care_notes", []),
        "last_call": ctx.get("last_call"),
        "how_they_sounded_on_earlier_calls": [
            {"day": checkin.say_the_day(v["date"], s.language), "sounded": voice_tone.describe(v["signs"]),
             **({"how_they_talked": v["talk_style"]} if v.get("talk_style") else {})}
            for v in ctx.get("voice_history", [])[:3]],
        "conditions": ctx["patient"]["conditions"],
    }


def readings_to_ask(s: VoiceSession) -> list[str]:
    """The care plan's readings, minus those they can't take (the cascade's readings stage asks the same)."""
    no_device = adapt.cannot_measure(s.context.get("adaptations"))
    return [r.ask_hint or f"their {r.name()} today" + ("" if r.how_often in ("every_call", "daily") else
                                                         " (only if they measured it)")
            for r in care_plans.plan_of(s.context).readings if r.kind not in no_device]


def agenda(s: VoiceSession) -> list[tuple[str, str]]:
    """The check-in's state machine, kept by code: what is still to ask, in order, as (id, what to do). Worked out from
    what the tools recorded in this call, so the model can't skip a dose, reading or doctor's question by forgetting it.
    Hotline calls have no agenda: they are about the patient's own questions."""
    if s.direction != "outbound" or not s.tools.verified:
        return []
    saved = [e for e in s.tools.events if e.get("result", {}).get("saved")]
    items = [(f"earlier:{ref}", f"ask about {ref} from get_patient_record (update_symptom / doctor_reply_told)")
             for ref in open_items(s)]
    logged: dict = {}
    for e in saved:
        if e.get("tool") == "log_medication":
            logged.setdefault((e["args"].get("slot"), e["args"].get("day", "today")), set()).update(e["result"].get("medicines", []))
    for slot, day in s.dose_slots_to_ask():
        meds = [p["drug"] for p in s.context["prescriptions"] if slot in p["when"] and p["drug"] not in logged.get((slot, day), ())]
        if meds:
            items.append((f"dose:{day}:{slot}", f"did they take {day}'s {slot} tablets ({', '.join(meds)})? -> log_medication"))
    plan = care_plans.plan_of(s.context)
    given = {e["args"].get("kind") for e in saved if e.get("tool") == "log_reading"}
    no_device = set(adapt.cannot_measure(s.context.get("adaptations"))) | {
        e["kind"] for e in s.tools.events if e.get("adapt") == "cannot_measure"}
    for r in plan.readings:
        if r.kind not in given and r.kind not in no_device and r.how_often in ("every_call", "daily"):
            items.append((f"reading:{r.kind}", f"ask {r.ask_hint or f'their {r.name()} today'} -> log_reading"))
    items += [(f"question:{q.id}", f"find out {q.ask} -> record_answer") for q in plan.questions
              if q.id not in s.answered_questions]
    # last, like a nurse - only in the instructions, the model skipped both and said goodbye (browser call, 3 Dec)
    items += [("feel", "ask how they feel today (a new problem -> log_symptom)"),
              ("doubts", "ask if they have any doubts or questions (answer with search_health_guide, or "
                         "create_doctor_ticket for the doctor)")]
    def answered(i: str) -> bool:
        """'How do you feel' / 'any doubts' record nothing: done once handed to the model and the patient has spoken
        since (browser call: both asked and answered, never closed - end_call refused and the model hung up anyway);
        a symptom check also answers 'how do you feel'."""
        hinted = s.agenda_hinted.get(i)
        return (hinted is not None and s.tools.patient_turn > hinted) or (i == "feel" and bool(s.checked_categories))
    return [(i, what) for i, what in items if i not in s.agenda_skipped and not (i in ("feel", "doubts") and answered(i))]


def open_items(s: VoiceSession) -> list[str]:
    """Earlier symptoms / doctor replies from get_patient_record not handled yet in this call."""
    left = []
    for ref, ids in s.memory_refs.items():
        done = all(i in s.followed_up for i in ids) if isinstance(ids, list) else ids in s.followed_up
        if not done:
            left.append(ref)
    return left


def _reminder(s: VoiceSession) -> str:
    refs = open_items(s)
    if not refs:
        return ""
    return (f"Still open from earlier calls and not asked yet: {', '.join(refs)} (see get_patient_record). Ask about it "
            "next (S = an earlier symptom: is it gone, better, same or worse? -> update_symptom; R = a doctor reply: tell "
            "it -> doctor_reply_told).")


HEARD_WITHIN_S = 20.0   # a tool that records what the patient said needs their words this recently
TRANSCRIPT_WAIT_S = 2.5  # the model calls the tool as soon as it hears them; their transcript can arrive just after
FRESH_S = 4.0            # a transcript line this recent is the answer the model just heard
_YEAR = re.compile(r"\b(?:19|20)\d\d\b")


async def patient_just_spoke(s: VoiceSession) -> bool:
    """A simulated call: right after connecting - before the patient said a word - the model called verify_identity
    with the example year from the tool description (which was the test patient's year), then 'recorded' an answer
    it made up and a symptom (an emergency alert). Tools that record what the patient said need their real words."""
    deadline = time.monotonic() + TRANSCRIPT_WAIT_S
    while True:
        if s.tools.patient_turn and time.monotonic() - s.last_patient_at < HEARD_WITHIN_S:
            return True
        if time.monotonic() > deadline:
            return False
        await asyncio.sleep(0.1)


async def identity_check(s: VoiceSession, year) -> dict | None:
    """None = go ahead with verify_identity; otherwise the reply (no identity attempt is used up).
    Live call: the patient said 1952, the transcript said 1982 (ஐம்பது / எண்பது sound alike) - the model, told to use
    the transcript's year, then tried 1982 three times within a second and the patient was locked out.
    Simulated call: the model called this 0.5 s before the transcript of the answer arrived, so the PREVIOUS answer
    (1982) overruled the right year it had just heard digit by digit - wait for this answer's transcript first."""
    called = time.monotonic()
    while ((s.verify_turn == s.tools.patient_turn or s.last_patient_at < called - FRESH_S)
           and time.monotonic() < called + TRANSCRIPT_WAIT_S):
        await asyncio.sleep(0.1)   # this answer's transcript can arrive just after the tool call
    if s.verify_turn == s.tools.patient_turn:
        return {"verified": False, "why": "one try per answer",
                "error": "Already tried with this answer. Ask their year of birth once more and wait for the reply."}
    fresh = s.last_patient_at >= called - FRESH_S   # an older line is a previous answer: not compared
    said = next((t for who, t in reversed(s.tools.recent_lines) if who == "patient"), "") if fresh else ""
    years = set(_YEAR.findall(said))
    s.verify_turn = s.tools.patient_turn
    if years and str(year) not in years and not s.year_confirm_asked:
        s.year_confirm_asked = True   # once: after that the year the model heard is checked as usual
        heard = min(years)
        return {"verified": False, "why": f"model heard {year}, transcript says {heard}",
                "instruction_for_agent": f"Not checked yet - two years sound alike on the phone. Ask once, kindly: "
                                         f"'{year} or {heard}?' (say both years in their language), then call "
                                         "verify_identity with the year they confirm."}
    return None


_SOUND_ALIKE = {2: 7, 7: 2}   # Tamil tens on a phone line: இருபது (20) / எழுபது (70)
# Decades that sound alike when a year is said in words: Tamil ஐம்பது 50 / எண்பது 80, இருபது 20 / எழுபது 70;
# Telugu యాభై 50 / ఎనభై 80
_YEAR_SOUND_ALIKE = {"ta": {2, 5, 7, 8}, "te": {5, 8}}


def year_digits_hint(s: VoiceSession, year) -> str | None:
    """After a failed identity try: ask for the year one digit at a time, once. Simulated calls: 'ஐம்பத்திரண்டு'
    (fifty-two) was heard as 1982 on every try and the patient was locked out. The other year is never offered - that
    would give the answer away."""
    try:
        tens = int(year) // 10 % 10
    except (TypeError, ValueError):
        return None
    if s.year_digits_asked or tens not in _YEAR_SOUND_ALIKE.get(s.language, ()):
        return None
    s.year_digits_asked = True
    return ("Not confirmed yet - on the phone some numbers sound alike (fifty / eighty). Kindly ask them to say their "
            "year of birth one digit at a time, then call verify_identity with those digits. Don't say any year "
            "yourself.")


def sound_alike(args: dict, language: str) -> list[tuple[int, int]]:
    """A simulated call: the patient said 120/80 (நூற்றிருபது), both the model and its transcript heard 170, she
    agreed to the read-back, and 170/80 was saved. (number said, the number it may really be) for each such value."""
    if language != "ta":
        return []
    out = []
    for key in ("value", "value2"):
        v = args.get(key)
        if isinstance(v, (int, float)) and (tens := int(v) // 10 % 10) in _SOUND_ALIKE:
            out.append((int(v), int(v) + (_SOUND_ALIKE[tens] - tens) * 10))
    return out


_YES = re.compile(r"ஆமா|ஆமாம்|ஆம்|சரி|கரெக்ட்|அதே|\b(?:yes|yeah|correct|right|aama|aamaa|amam|sari|haan|ha|ji|sahi|avunu|avnu|sare)\b|हाँ|हां|जी|सही|అవును|అవునండి|ఔను|సరే|కరెక్ట్",
                  re.IGNORECASE)


def confirmed_by_patient(s: VoiceSession, args: dict) -> bool:
    """patient_confirmed is the model's claim: the patient's last words must be a yes or repeat the number. Live call:
    the model asked "before tea?", got "no, before breakfast", and marked the sugar as read back and confirmed."""
    last = next((t for who, t in reversed(s.tools.recent_lines) if who == "patient"), "")
    numbers = [str(int(v)) for k in ("value", "value2") if isinstance(v := args.get(k), (int, float))]
    return bool(_YES.search(last)) or (bool(numbers) and all(n in last for n in numbers))


async def confirmed_by_patient_soon(s: VoiceSession, args: dict) -> bool:
    """The model calls log_reading the moment it hears "yes"; that yes reaches the transcript a moment later (a live
    call: 2 ms later - the reading was refused). Wait briefly for it."""
    deadline = time.monotonic() + TRANSCRIPT_WAIT_S
    while not confirmed_by_patient(s, args):
        if time.monotonic() > deadline:
            return False
        await asyncio.sleep(0.1)
    return True


# Browser calls: right after its greeting the model called verify_identity with a made-up year; told "ask, then wait"
# it asked the whole greeting again in the same breath. So: if it has just asked, it says nothing more.
NOT_HEARD = {"saved": False, "error": "The patient has not answered yet - nothing was saved. If you have just asked, say "
                                       "NOTHING more and do not repeat yourself: wait silently for their reply. Never "
                                       "answer for them or guess what they will say."}
NEEDS_WORDS = {"verify_identity", "log_medication", "log_reading", "log_symptom", "update_symptom",
               "finish_symptom_check", "create_doctor_ticket", "doctor_reply_told"}


def build_tools(s: VoiceSession, gate) -> list[FunctionSchema]:
    """`gate` is the OutputGate: speaks the fixed sentences and ends the call after the goodbye."""

    async def reply(params: FunctionCallParams, result: dict):
        from app.voice.guards import take_pending, note
        if pending := take_pending(s):   # quiet notes travel with a tool result: safe, the model is waiting for it
            result = {**result, "system_note": note(" ".join(pending))}
        if (items := agenda(s)) and not (s.symptom_check or s.tools.emergency or s.closing):
            i, what = items[0]   # code picks what comes next; the model says it in its own words
            s.agenda_hinted.setdefault(i, s.tools.patient_turn)
            result = {**result, "next_on_agenda": f"{what} (id {i}; when this is dealt with, go on to the next)"}
        logger.info(f"LIVE TOOL {params.function_name}({params.arguments}) -> {str(result)[:300]}")
        await params.result_callback(result)

    def shared(name: str):
        async def handler(params: FunctionCallParams):
            args = dict(params.arguments)
            if name in NEEDS_WORDS and not await patient_just_spoke(s):
                logger.warning(f"LIVE TOOL REFUSED {name}({args}): the patient has not spoken")
                return await reply(params, NOT_HEARD)
            if name == "verify_identity" and (refusal := await identity_check(s, args.get("year_of_birth"))):
                logger.warning(f"LIVE TOOL REFUSED verify_identity({args}): {refusal['why']}")
                return await reply(params, refusal)
            result = await run_tool(name, args, s.tools)
            if (name == "verify_identity" and result.get("verified") is False and "instruction_for_agent" not in result
                    and (hint := year_digits_hint(s, args.get("year_of_birth")))):
                result = {**result, "instruction_for_agent": hint}
            if name == "verify_identity" and result.get("verified"):
                # simulated call: the model never called get_patient_record, so earlier symptoms were never followed
                # up (their refs are set there) - the record comes with the identity check, in code
                result = {**result, "patient_record": patient_record(s)}
            await reply(params, result)
        return _shared(name, handler)

    async def record_answer(params: FunctionCallParams):
        args = dict(params.arguments)
        result, sign = await checkin.record_answer(s, args)
        if sign and (task := start_check(sign, str(args.get("answer", "")))):   # a worrying answer = a warning sign
            result["instruction_for_agent"] = "Start a symptom check now. " + task
        await reply(params, result)

    async def cannot_measure(params: FunctionCallParams):
        await reply(params, await checkin.cannot_measure(s, str(params.arguments.get("kind", ""))))

    def needs_words(handler):
        async def guarded(params: FunctionCallParams):
            if not await patient_just_spoke(s):
                logger.warning(f"LIVE TOOL REFUSED {params.function_name}({dict(params.arguments)}): the patient has not spoken")
                return await reply(params, NOT_HEARD)
            await handler(params)
        return guarded

    def start_check(category: str, said: str, trend: str = "new", symptom_id: str | None = None,
                    earlier: str = "") -> str | None:
        if not checkin.can_start_symptom_check(s, category):
            return None
        c = checkin.start_symptom_check(s, category, said, trend, symptom_id)
        return checkin.symptom_task(c, said, earlier)

    @needs_words
    async def log_reading(params: FunctionCallParams):
        args = dict(params.arguments)
        kind = args.get("kind")
        if kind in s.readings_heard:   # a read-back or recheck is under way: checkin.missed_readings waits again
            s.readings_heard[kind]["turn"] = s.tools.patient_turn
        if not args.pop("patient_confirmed", False) or not await confirmed_by_patient_soon(s, args):
            # read back first, like a nurse - a misheard number is saved for good
            return await reply(params, {"saved": False, "instruction_for_agent": (
                "Not saved yet: read the numbers back once, asking whether you HEARD them right - not whether the "
                "number is good (simulated call: '132, சரியா?' was taken as 'is 132 okay?' and the patient kept saying "
                "only the doctor can tell). E.g. 'நீங்க சொன்னது நூத்தி இருபது, எண்பது தானே?'. Then call log_reading "
                "again with patient_confirmed=true after their yes.")})
        sys_, dia = args.get("value"), args.get("value2")
        if (args.get("kind") == "bp" and isinstance(sys_, (int, float)) and isinstance(dia, (int, float)) and 0 <= sys_ - dia < 20
                and not args.pop("gap_checked", False)):
            # live call: "100 / 98" was saved - upper and lower this close is almost always a misheard number
            return await reply(params, {"saved": False, "instruction_for_agent": (
                f"Not saved yet: {int(sys_)} and {int(dia)} are very close for a BP reading, so one number may have "
                "been misheard. Kindly ask them to read the upper and the lower number again from the machine, then "
                "call log_reading with those numbers, patient_confirmed=true and gap_checked=true.")})
        if (pairs := sound_alike(args, s.language)) and not args.pop("tens_checked", False):
            ask = " and ".join(f"{a} or {b}" for a, b in pairs)
            return await reply(params, {"saved": False, "instruction_for_agent": (
                f"Not saved yet: on the phone some numbers sound alike (இருபது 20 / எழுபது 70). Ask once, kindly, "
                f"which they said: {ask}? - say both numbers in Tamil words. Then call log_reading again with the number "
                "they choose, patient_confirmed=true and tens_checked=true.")})
        args.pop("tens_checked", None)
        args.pop("gap_checked", None)
        # confirmed above against the patient's own words; the shared tool's digit check can't see a read-back the
        # model speaks as Tamil number words (browser call: BP read back and confirmed 5 times, never saved)
        result = await run_tool("log_reading", {**args, "patient_confirmed": True}, s.tools)
        if result.get("saved") and (heard := s.readings_heard.pop(kind, None)):
            s.readings_saved[kind] = heard["values"]
        await reply(params, result)

    async def get_record(params: FunctionCallParams):
        if not s.tools.verified:
            return await reply(params, {"error": "Identity not verified yet: ask the year of birth, call verify_identity."})
        await reply(params, patient_record(s))

    @needs_words
    async def log_symptom(params: FunctionCallParams):
        result = await run_tool("log_symptom", dict(params.arguments), s.tools)
        if category := checkin.symptom_to_check(s, result):
            said = next((t for who, t in reversed(s.tools.recent_lines) if who == "patient"), result["description"])
            if task := start_check(category, said, symptom_id=result.get("symptom_id")):
                result["instruction_for_agent"] = task
        if reminder := _reminder(s):
            result["after_this_check"] = reminder
        await reply(params, result)

    @needs_words
    async def finish_check(params: FunctionCallParams):
        if not s.symptom_check:
            return await reply(params, {"error": "No symptom is being checked: call log_symptom first."})
        result, level = await checkin.complete_symptom_check(s, dict(params.arguments), gate.speak_fixed)
        if level == 3:
            from app.voice.guards import EMERGENCY_NEXT
            result["instruction_for_agent"] = ("The system has just told them to call 108 and is alerting their family "
                                               "and doctor. " + EMERGENCY_NEXT)
        elif level == 2:
            result["instruction_for_agent"] = (
                "The system has just told them which warning signs mean calling 108. In one short sentence say their "
                "doctor has been informed right away. Then kindly ask them to say in their own words what they will do "
                "if it gets worse (teach-back); praise them if right, gently repeat the key point if not. Then continue.")
        elif level == 1:
            result["instruction_for_agent"] = ("The system has just told them when to get help. In one short sentence say "
                                               "their doctor will see this in today's report, then continue the check-in.")
        if level is not None:
            s.symptom_check = {}
        await reply(params, result)

    @needs_words
    async def update_symptom(params: FunctionCallParams):
        args = dict(params.arguments)
        ids = s.memory_refs.get(str(args.get("ref", "")).upper())
        if not isinstance(ids, list):
            return await reply(params, {"saved": False, "error": "unknown ref"})
        status = args.get("status") if args.get("status") in {"gone", "better", "same", "worse"} else "same"
        result = {}
        for symptom_id in ids:
            result = await followup.update_symptom(s.tools, uuid.UUID(symptom_id), status, args.get("patient_said", ""))
            s.followed_up.add(symptom_id)
        if status in ("same", "worse") and result.get("saved"):
            sym = result["symptom"]
            task = start_check(checkin.category_of(s, ids[0]), args.get("patient_said") or sym, status, ids[0],
                               f"Earlier they reported '{sym}'; today it is {status.upper()}. ")
            if task:
                result["instruction_for_agent"] = task
        await reply(params, result)

    @needs_words
    async def reply_told(params: FunctionCallParams):
        ticket_id = s.memory_refs.get(str(params.arguments.get("ref", "")).upper())
        if not ticket_id or isinstance(ticket_id, list):
            return await reply(params, {"saved": False, "error": "unknown ref"})
        s.followed_up.add(ticket_id)
        await reply(params, await followup.mark_reply_told(s.tools, uuid.UUID(ticket_id)))

    async def voice_concern(params: FunctionCallParams):
        args = dict(params.arguments)
        signs = [x for x in args.get("signs") or [] if x in voice_tone.SIGNS]
        result = await listener.handle_signs(s, gate, signs, str(args.get("what_you_heard", "")), "model")
        if result["level"] and result["level"] < 3:
            result["instruction_for_agent"] += (" If you still hear the same thing in their voice after they answer, "
                                                "call report_voice_concern again.")
        await reply(params, result)

    async def needs_more_time(params: FunctionCallParams):
        """They speak slowly or pause mid-sentence: the system waits longer before the model answers - from the end of
        this turn (bot.py reconnects Gemini with the new wait) and on later calls (adapt.py 'more_time')."""
        a = dict(s.context.get("adaptations") or {})
        if not a.get("more_time"):
            a["more_time"] = True
            s.context["adaptations"] = a
            s.wait_ms_pending = adapt.LIVE_SLOW_SILENCE_MS
            if s.tools.verified:   # someone else on the phone: this call only
                await adapt.update(s.patient_id, {"more_time": True}, source="call")
            s.tools.events.append({"adapt": "more_time"})
        await reply(params, {"ok": True, "instruction_for_agent": (
            "Don't mention it. From now on give them time: short, simple questions, never finish their sentences, "
            "and don't ask again quickly - the system now waits longer before you answer.")})

    async def agenda_item_done(params: FunctionCallParams):
        """An agenda item with nothing to record: didn't check today, doesn't know, doesn't want to say."""
        said = str(params.arguments.get("id", "")).strip()
        # the id, or (a browser call) the item's text the model copied instead
        i = next((x for x, what in agenda(s) if said in (x, what) or (len(said) > 15 and said in what)), None)
        if i is None:
            return await reply(params, {"ok": False, "error": "unknown id: use the id from next_on_agenda"})
        s.agenda_skipped.add(i)
        s.tools.events.append({"agenda_skipped": i, "why": str(params.arguments.get("why", ""))})
        await reply(params, {"ok": True})

    async def end_call(params: FunctionCallParams):
        args = dict(params.arguments)
        if s.symptom_check and not s.tools.emergency and not s.symptom_check.get("end_reminded"):
            s.symptom_check["end_reminded"] = True   # live call: a dizziness check was dropped half-way
            return await reply(params, {"ok": False, "instruction_for_agent": (
                "The symptom check is not finished: ask the warning-sign questions you were given, one at a time, then "
                "call finish_symptom_check. Then call end_call.")})
        if open_items(s) and not s.end_reminded and not s.tools.emergency:
            s.end_reminded = True   # once: the model is sent back, then the call may end anyway
            return await reply(params, {"ok": False, "instruction_for_agent": _reminder(s) + " Then call end_call."})
        if (items := agenda(s)) and not s.agenda_reminded and not s.tools.emergency:
            s.agenda_reminded = True   # once: a patient who wants to stop is not kept on the line
            return await reply(params, {"ok": False, "instruction_for_agent": (
                "The check-in is not finished. Still to ask, one at a time: " + "; ".join(w for _, w in items)
                + ". If they can't or don't want to answer one, call agenda_item_done with its id. If they want to end "
                "the call now, call end_call again.")})
        signs = [x for x in args.get("voice_today") or [] if x in voice_tone.SIGNS]
        await followup.save_voice_note(s.tools, "end", signs, str(args.get("voice_note", "")),
                                       talk_style=str(args.get("how_they_talked", "")))
        s.closing = True
        gate.arm_end()
        await reply(params, {"ok": True, "instruction_for_agent": "Now say a short, warm goodbye. Ask nothing."})

    reading_spec = log_reading_spec(care_plans.plan_of(s.context))["function"]   # this patient's readings
    return [
        shared("verify_identity"),
        FunctionSchema("get_patient_record", "The patient's medicines, doses to ask about, what is still open from earlier "
                       "calls and doctor replies to pass on. Call right after identity is verified.", {}, [], get_record),
        shared("search_health_guide"),
        shared("log_medication"),
        FunctionSchema("log_reading", reading_spec["description"],
                       {**reading_spec["parameters"]["properties"],
                        "patient_confirmed": {"type": "boolean", "description": "true only after you read the numbers "
                                              "back as a question and they said yes"},
                        "tens_checked": {"type": "boolean", "description": "true only after you asked which of two "
                                         "sound-alike numbers they said (when told to)"},
                        "gap_checked": {"type": "boolean", "description": "true only after they read a BP again "
                                        "because the two numbers were very close (when told to)"}},
                       reading_spec["parameters"].get("required", []), log_reading),
        FunctionSchema("log_symptom", TOOL_SPECS["log_symptom"]["function"]["description"] + " The result says what to "
                       "ask next.", TOOL_SPECS["log_symptom"]["function"]["parameters"]["properties"],
                       ["description", "severity"], log_symptom),
        FunctionSchema("finish_symptom_check", "Report what you found out about the symptom being checked. Code decides "
                       "what happens next (doctor / emergency).", {
                           "what_it_feels_like": {"type": "string", "description": "In English, in the patient's words"},
                           "started": {"type": "string"}, "happening_now": {"type": "boolean"},
                           "how_bad": {"type": "string", "enum": ["mild", "moderate", "severe"],
                                       "description": "mild = can do usual work; moderate = has to stop and rest; "
                                                      "severe = can't do anything"},
                           "trend": {"type": "string", "enum": ["new", "better", "same", "worse"]},
                           "red_flags_present": {"type": "array", "items": {"type": "string"},
                                                 "description": "warning-sign ids they said yes to"},
                           "notes": {"type": "string"}},
                       ["how_bad", "red_flags_present"], finish_check),
        FunctionSchema("update_symptom", "Record how an earlier symptom (ref from get_patient_record) is today.", {
                           "ref": {"type": "string"}, "status": {"type": "string", "enum": ["gone", "better", "same", "worse"]},
                           "patient_said": {"type": "string", "description": "What they said, in English"}},
                       ["ref", "status"], update_symptom),
        FunctionSchema("doctor_reply_told", "Call after telling the patient a doctor reply (ref from get_patient_record).",
                       {"ref": {"type": "string"}}, ["ref"], reply_told),
        shared("create_doctor_ticket"),
        FunctionSchema("record_answer", "Save the answer to one of the doctor_questions (not a symptom).", {
                           "id": {"type": "string", "description": "The question's id from doctor_questions"},
                           "answer": {"type": "string", "description": "What they said, in English"},
                           "concern": {"type": "boolean", "description": "true only if the answer matches the "
                                       "question's concern_if"}},
                       ["id", "answer", "concern"], needs_words(record_answer)),
        FunctionSchema("cannot_measure", "Call when the patient says they CAN'T take a reading at all: no machine, it is "
                       "broken, strips ran out (not just 'didn't check today').", {
                           "kind": {"type": "string", "description": "The reading kind, e.g. bp, sugar, weight, spo2"}},
                       ["kind"], cannot_measure),
        FunctionSchema("report_voice_concern", "Call as soon as you HEAR something worrying in HOW they sound (not in "
                       "their words): compared with a calm, normal voice - and with how they sounded on earlier calls. "
                       "Code decides what happens; the result says what to ask.", {
                           "signs": {"type": "array", "items": {"type": "string", "enum": VOICE_SIGNS}},
                           "what_you_heard": {"type": "string", "description": "In English, e.g. 'gasping between words'"}},
                       ["signs", "what_you_heard"], voice_concern),
        FunctionSchema("needs_more_time", "Call as soon as you notice they speak slowly, pause in the middle of a "
                       "sentence, or you started answering before they finished ('wait', 'let me finish'). Code makes "
                       "the system wait longer before you answer, now and on later calls.", {}, [], needs_more_time),
        FunctionSchema("agenda_item_done", "Call when an item from next_on_agenda has nothing to record: they didn't "
                       "check it today, don't know, or don't want to answer.", {
                           "id": {"type": "string", "description": "The item's id from next_on_agenda"},
                           "why": {"type": "string", "description": "In English, e.g. 'did not check sugar today'"}},
                       ["id"], agenda_item_done),
        FunctionSchema("end_call", "Call when the check-in is finished and they have no more questions; then say goodbye.", {
                           "voice_today": {"type": "array", "items": {"type": "string", "enum": VOICE_SIGNS},
                                           "description": "How they sounded overall today; [] if calm and normal"},
                           "voice_note": {"type": "string", "description": "One short line in English on how they sounded"},
                           "how_they_talked": {"type": "string", "description": "Only what you observed, e.g. 'asked to "
                                               "repeat twice', 'preferred short questions', 'mixed English words' - no "
                                               "diagnosis. '' if nothing notable"}},
                       ["voice_today"], end_call),
    ]
