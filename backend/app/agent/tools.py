"""Tools the LLM can call. Shared by the chat agent and the voice agent.

Every tool runs real Python: thresholds, escalation and validation happen here, so the LLM can't skip them.
There is deliberately no tool that can create, stop or change a prescription.
"""

import asyncio
import json
import logging
import os
import re
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone

from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert

from app import care_plans
from app.agent import reading_check
from app.db import SessionLocal
from app.knowledge import health_guide
from app.models import (
    Alert,
    AlertSource,
    AlertStatus,
    AuditLog,
    Channel,
    Consent,
    Conversation,
    ConversationStatus,
    DoseSlot,
    MedicationLog,
    Patient,
    Prescription,
    Severity,
    Reading,
    Source,
    Symptom,
    Ticket,
)
from app.safety import danger_words
from app.safety.thresholds import assess, out_of_range
from app.services.context import get_patient_context, invalidate_context
from app.services.escalation import raise_alert

log = logging.getLogger("tools")
IST = timezone(timedelta(hours=5, minutes=30))
DOSE_DUE_HOUR = {"morning": 5, "afternoon": 12, "night": 17}   # IST hour from which today's dose can be taken / missed


def now_ist() -> datetime:
    """The time for dose decisions. Simulated-patient evals set NALAM_EVAL_CLOCK=09:30 (not read from .env) so a run at
    1 AM behaves like a real 9:30 call; real calls never set it."""
    now = datetime.now(IST)
    if clock := os.getenv("NALAM_EVAL_CLOCK"):
        h, m = (int(x) for x in clock.split(":"))
        now = now.replace(hour=h, minute=m)
    return now


@dataclass
class ToolContext:
    patient_id: uuid.UUID
    conversation_id: uuid.UUID
    channel: Channel
    verified: bool
    identity_attempts: int = 0
    emergency: bool = False
    emergency_spoken: bool = False  # voice: fixed emergency sentence already said this turn
    emergency_vital_id: uuid.UUID | None = None  # the reading that caused the emergency, if any (a correction can undo it)
    events: list[dict] = field(default_factory=list)  # what happened, for the UI / call log
    recent_lines: list[tuple[str, str]] = field(default_factory=list)  # ("bot"|"patient", text), for the reading check
    judge_task: object | None = None          # the judge's check of the latest patient turn (agent/judge.py), running
    reading_mismatches: int = 0               # times in a row the judge's numbers disagreed (stop asking after 2)
    readback_misses: int = 0                  # times in a row log_reading came before the numbers were read back
    med_change_asked: bool = False            # the judge heard a medicine-change request in the latest patient turn
    guide_answers: list = field(default_factory=list)   # the guide answers search_health_guide returned this turn
    safety_net_given: bool = False            # code has told the patient when to call 108 (the agent may repeat it)
    patient_turn: int = 0                     # number of patient turns so far (voice)
    guide_search_turn: int = -1               # patient turn of the last search_health_guide call

    @property
    def source(self) -> Source:
        return Source.chat if self.channel == Channel.chat else Source.voice


EMERGENCY_INSTRUCTION = (
    "EMERGENCY: Stop all other questions. Calmly tell the patient to call 108 right now, or ask someone nearby to call. "
    "Tell them their family and doctor are being informed. If the doctor's instructions cover this situation "
    "(first aid for this situation), read those instructions out. Stay with them and keep sentences very short."
)


def _spec(name: str, description: str, properties: dict, required: list[str] | None = None) -> dict:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {"type": "object", "properties": properties, "required": required or []},
        },
    }


TOOL_SPECS: dict[str, dict] = {
    "verify_identity": _spec(
        "verify_identity",
        "Check the patient's identity using the year of birth they said. Must succeed before any medical detail is shared.",
        {"year_of_birth": {"type": "integer", "description": "The 4-digit year exactly as the patient said it"}},
        ["year_of_birth"],
    ),
    "record_consent": _spec(
        "record_consent",
        "Record whether the patient agreed to calls being recorded and their health data being shared with their doctor.",
        {"given": {"type": "boolean"}},
        ["given"],
    ),
    "get_patient_context": _spec(
        "get_patient_context",
        "Get the patient's prescriptions, last 7 days of readings, doctor's instructions and doctor replies.",
        {},
    ),
    "log_reading": _spec(
        "log_reading",
        "Save a reading the patient reported (BP, sugar, weight, oxygen, temperature, pain score ...). Returns whether it "
        "is in range.",
        {
            "kind": {"type": "string", "description": "Which reading (see the list in the patient's care plan)"},
            "value": {"type": "number", "description": "The number; for BP the upper (systolic) number"},
            "value2": {"type": "number", "description": "Only for two-number readings: for BP the lower (diastolic) number"},
            "context": {"type": "string", "description": "For sugar: fasting, post_meal or random"},
            "hours_ago": {"type": "number", "description": "How long ago it was measured; 0 if just now"},
            "corrects_previous": {"type": "boolean", "description": "true if the patient is CORRECTING a reading of this kind "
                                  "they gave earlier in this conversation (e.g. 'no, not 190, it was 90'): the wrong one is replaced. "
                                  "(A second reading of the same kind taken at the same time is treated as a correction anyway.)"},
        },
        ["kind", "value"],
    ),
    "log_medication": _spec(
        "log_medication",
        "Record whether the patient took or missed a prescribed medicine dose.",
        {
            "drug": {"type": "string", "description": "Medicine name as in the prescription, e.g. Metformin. Use 'all' for every medicine."},
            "slot": {"type": "string", "enum": ["morning", "afternoon", "night"]},
            "taken": {"type": "boolean"},
            "day": {"type": "string", "enum": ["today", "yesterday"]},
        },
        ["drug", "slot", "taken"],
    ),
    "log_symptom": _spec(
        "log_symptom",
        "Record a symptom the patient actually has, with severity. Never call it for 'no problems', for a reading "
        "(number) or for the answer to one of the doctor's questions (that is record_answer).",
        {
            "description": {"type": "string", "description": "Symptom in English, in the patient's words where possible"},
            "severity": {"type": "string", "enum": ["mild", "moderate", "severe"]},
        },
        ["description", "severity"],
    ),
    "create_doctor_ticket": _spec(
        "create_doctor_ticket",
        "Send the patient's question to their doctor when the answer is not in the prescription or doctor's instructions.",
        {"question": {"type": "string", "description": "The question, translated to English"},
         "after_guide_check": {"type": "boolean", "description": "true only if the clinic guide answers you got did not fit"}},
        ["question"],
    ),
    "search_health_guide": _spec(
        "search_health_guide",
        "Look up the clinic's approved answer to a common question about food, drinks (tea/coffee), fasting, exercise, "
        "home remedies or how to take a reading. Use it before answering any such question. Never for changing medicines.",
        {"question": {"type": "string", "description": "The patient's question, translated to simple English"}},
        ["question"],
    ),
    "escalate": _spec(
        "escalate",
        "Raise an alert. Level 1 = add to doctor's report, 2 = SMS doctor now, 3 = emergency (family + doctor, patient told to call 108).",
        {"level": {"type": "integer", "enum": [1, 2, 3]}, "reason": {"type": "string"}},
        ["level", "reason"],
    ),
    "schedule_callback": _spec(
        "schedule_callback",
        "Book another call later ONLY when the patient asks to be called back or says they are busy now, or when a "
        "tool instruction says to re-check a reading. Never as a routine follow-up: daily calls are already automatic. "
        "Tell the patient the exact time it returns.",
        {"minutes_from_now": {"type": "integer", "minimum": 5, "maximum": 1440}, "reason": {"type": "string"}},
        ["minutes_from_now", "reason"],
    ),
}

# Tools allowed before identity is verified: emergencies must work for whoever is on the line.
_PRE_VERIFICATION = {"verify_identity", "escalate", "log_symptom", "record_consent", "schedule_callback"}


def tool_specs(names: list[str] | None = None, plan: care_plans.Plan | None = None) -> list[dict]:
    return [log_reading_spec(plan) if n == "log_reading" and plan else TOOL_SPECS[n] for n in (names or TOOL_SPECS)]


def log_reading_spec(plan: care_plans.Plan) -> dict:
    """log_reading described with THIS patient's readings (the kind list and what value / value2 mean)."""
    spec = json.loads(json.dumps(TOOL_SPECS["log_reading"]))
    kinds = []
    for r in plan.readings:
        nums = " and ".join(f"{'value' if i == 0 else 'value2'} = {r.field_say.get(f, f)}" for i, f in enumerate(r.fields))
        ctx = f"; context: {' / '.join(r.contexts)}" if r.contexts else ""
        kinds.append(f"'{r.kind}' ({r.name()}, {r.unit}: {nums}{ctx})")
    others = [k for k in care_plans.library() if not any(r.kind == k for r in plan.readings)]
    spec["function"]["parameters"]["properties"]["kind"]["description"] = (
        "This patient's readings: " + "; ".join(kinds) + (f". Also accepted if they report one: {', '.join(others)}"
                                                           if others else ""))
    return spec


async def run_tool(name: str, args: dict, ctx: ToolContext) -> dict:
    if name not in TOOL_SPECS:
        return {"error": f"unknown tool {name}"}
    if not ctx.verified and name not in _PRE_VERIFICATION:
        return {"error": "Identity not verified yet. Ask for the year of birth and call verify_identity first."}
    try:
        result = await _HANDLERS[name](args or {}, ctx)
    except Exception as e:  # a broken tool must not crash the call
        log.exception("tool %s failed", name)
        result = {"error": f"tool failed: {type(e).__name__}"}
    ctx.events.append({"tool": name, "args": args, "result": result})
    return result


# ---------- handlers ----------

async def _verify_identity(args: dict, ctx: ToolContext) -> dict:
    ctx.identity_attempts += 1
    async with SessionLocal() as s:
        patient = await s.get(Patient, ctx.patient_id)
        ok = int(args.get("year_of_birth", 0)) == patient.year_of_birth
        if ok:
            ctx.verified = True
            conv = await s.get(Conversation, ctx.conversation_id)
            conv.identity_verified = True
            await s.commit()
            return {"verified": True, "patient_name": patient.name, "consent_on_file": patient.consent_given_at is not None}
    if ctx.identity_attempts >= 3:
        return {"verified": False, "instruction_for_agent": "Identity could not be confirmed. Politely say you will call back later and end the call. Share no medical details."}
    return {"verified": False, "attempts_left": 3 - ctx.identity_attempts}


async def _record_consent(args: dict, ctx: ToolContext) -> dict:
    given = bool(args.get("given"))
    async with SessionLocal() as s:
        s.add(Consent(patient_id=ctx.patient_id, conversation_id=ctx.conversation_id, kind="call_recording_and_data", given=given))
        if given:
            patient = await s.get(Patient, ctx.patient_id)
            patient.consent_given_at = patient.consent_given_at or datetime.now(timezone.utc)
        await s.commit()
    if not given:
        return {"recorded": True, "instruction_for_agent": "Patient declined. Thank them, say the doctor's clinic will contact them, and end the call."}
    return {"recorded": True}


async def _get_patient_context(args: dict, ctx: ToolContext) -> dict:
    async with SessionLocal() as s:
        return await get_patient_context(s, ctx.patient_id)


async def _log_reading(args: dict, ctx: ToolContext) -> dict:
    kind = str(args.get("kind") or "").strip().lower()
    measured_at = datetime.now(timezone.utc) - timedelta(hours=float(args.get("hours_ago") or 0))
    async with SessionLocal() as s:
        context = await get_patient_context(s, ctx.patient_id)
        plan = care_plans.plan_of(context)
        d = plan.reading(kind)
        if d is None:
            known = ", ".join(r.kind for r in plan.readings) or ", ".join(care_plans.library())
            return {"saved": False, "error": f"unknown reading '{kind}'. Use one of: {known}"}
        values = {f: args.get(k) for f, k in zip(d.fields, ("value", "value2"))}
        values = {f: (int(v) if isinstance(v, float) and v.is_integer() else v) for f, v in values.items()}
        if missing := out_of_range(d, values):
            return {"saved": False, "instruction_for_agent": f"That {d.name()} reading seems unusual or incomplete. Ask "
                                                             f"the patient for {missing} again, slowly."}
        reading_context = args.get("context") if args.get("context") in d.contexts else d.default_context

        # Voice: save only what was read back to the patient first ("112, சரியா?"). Eval run: the patient said one
        # number, the judge heard none, and the LLM saved BP 112/72 - a made-up 72.
        # patient_confirmed: the voice bot already checked the patient's yes to its read-back (voice/tools.py)
        if (ctx.channel != Channel.chat and not args.get("patient_confirmed") and not read_back(values, ctx.recent_lines)
                and ctx.readback_misses < 2):
            ctx.readback_misses += 1
            nums = " / ".join(str(v) for v in values.values())
            return {"saved": False, "instruction_for_agent":
                    f"Not saved: read it back first as one short question about what you HEARD, not whether it is good ('you said "
                    f"{nums}, didn't you?' in the call's language, with the "
                    f"labels for a two-number reading) and save it only after they say yes. Never fill in a number "
                    f"they didn't say - ask for it."}
        ctx.readback_misses = 0

        # Second check (voice): the judge read the patient's own words independently (agent/judge.py).
        verdict = reading_check.compare(kind, values, await reading_check.latest(ctx))
        if verdict.status == "mismatch":
            ctx.events.append({"safety": "reading_check_mismatch", "kind": kind, "heard": verdict.heard})
            if ctx.reading_mismatches < 2:
                ctx.reading_mismatches += 1
                log.warning(f"Reading check: LLM gave {values}, judge heard {verdict.heard} - asking again")
                return {"saved": False, "instruction_for_agent":
                        f"Not saved: a second check of the patient's words heard {d.name()} {verdict.heard}, which is not "
                        f"what you passed. Ask the patient to say the {d.name()} once more, slowly, then repeat it back."}
            log.warning(f"Reading check disagreed twice for {kind}; saving the agent's numbers")
        ctx.reading_mismatches = 0
        if verdict.corrected:
            args = {**args, "corrects_previous": True}

        a = assess(d, values, reading_context)
        reading = Reading(patient_id=ctx.patient_id, conversation_id=ctx.conversation_id, kind=kind, values=values,
                          unit=d.unit, context=reading_context, status=a.status, level=a.level, source=ctx.source,
                          measured_at=measured_at)
        # A second reading of the same kind (same context, measured around the same time) in ONE conversation is a
        # correction ("120... no, 100"), even if the LLM forgot corrects_previous: replace the earlier one in code.
        replaced = await _replace_previous_reading(s, d, ctx, explicit=bool(args.get("corrects_previous")),
                                                   measured_at=measured_at, context=reading_context)
        s.add(reading)
        await s.flush()
        result: dict = {"saved": True, "kind": kind, "status": a.status, "in_range": a.level == 0, "note": a.reason}
        if replaced:
            result["replaced_wrong_reading"] = replaced
        if a.level >= 1:
            await raise_alert(s, patient_id=ctx.patient_id, level=a.level, reason=a.reason, source=AlertSource.threshold,
                              dedupe_key=f"reading:{reading.id}", conversation_id=ctx.conversation_id,
                              details={"reading_id": str(reading.id)})
            result["alert_level"] = a.level
        await s.commit()
    await invalidate_context(ctx.patient_id)

    if kind in ((context.get("adaptations") or {}).get("cannot_measure") or {}):   # they can measure it again
        from app.voice import adapt
        await adapt.update(ctx.patient_id, {"cannot_measure": {kind: None}})
    if a.level >= 3:
        ctx.emergency = True
        ctx.emergency_vital_id = reading.id
        result["instruction_for_agent"] = EMERGENCY_INSTRUCTION
    elif a.level == 2:
        result["instruction_for_agent"] = (
            "This reading is outside the doctor's safe range. Tell the patient calmly that you have informed their doctor right away. "
            "If the doctor's instructions cover this, read them out. Ask how they are feeling now."
        )
    elif a.level == 1:
        result["instruction_for_agent"] = "Slightly outside target. Don't alarm the patient and don't say you saved it; the doctor will see it in the report. Just continue."
    return result


SAME_READING_WINDOW = timedelta(hours=2)


async def _replace_previous_reading(s, d: care_plans.ReadingDef, ctx: ToolContext, explicit: bool = False,
                                    measured_at: datetime | None = None, context: str | None = None) -> str | None:
    """The patient corrected a number: delete the wrong reading from THIS conversation and resolve the alerts it raised
    (threshold alerts, plus any agent escalation that quoted it). Kept in the audit log; the doctor sees resolved alerts.
    explicit=False (automatic): only a reading of the same kind / context measured within 2 hours counts, so
    "this morning 140, last night 150" stays two readings."""
    q = select(Reading).where(Reading.conversation_id == ctx.conversation_id, Reading.kind == d.kind)
    if not explicit:
        if context is not None:
            q = q.where(Reading.context == context)
        if measured_at is not None:
            q = q.where(Reading.measured_at.between(measured_at - SAME_READING_WINDOW, measured_at + SAME_READING_WINDOW))
    old = await s.scalar(q.order_by(Reading.measured_at.desc()).limit(1))
    if old is None:
        return None
    text = "/".join(care_plans._num(old.values.get(f)) for f in d.fields)
    alerts = (await s.scalars(select(Alert).where(Alert.patient_id == ctx.patient_id, Alert.status == AlertStatus.open,
                                                  Alert.conversation_id == ctx.conversation_id))).all()
    for al in alerts:
        if al.dedupe_key in (f"reading:{old.id}", f"vital:{old.id}") or (al.source == AlertSource.agent and text in al.reason):
            al.status = AlertStatus.resolved
            al.details = {**(al.details or {}), "resolved_reason": f"patient corrected the reading {text}"}
    if ctx.emergency_vital_id == old.id:  # the emergency came only from the wrong number
        ctx.emergency = False
        ctx.emergency_vital_id = None
    s.add(AuditLog(actor="agent", action="correct_reading", entity="reading", entity_id=str(old.id)))
    await s.delete(old)
    await s.flush()
    log.info("Reading %s corrected by the patient (conversation %s)", text, ctx.conversation_id)
    return text


def read_back(values: dict, lines: list[tuple[str, str]]) -> bool:
    """Did the bot's last line say every number about to be saved? (12.0 counts as 12)"""
    said = next((text for who, text in reversed(lines) if who == "bot"), "")
    nums = re.findall(r"\d+(?:\.\d+)?", said)
    spoken = {n for n in nums} | {str(int(float(n))) for n in nums if float(n).is_integer()}
    return all(str(v) in spoken for v in values.values() if v is not None)


async def _log_medication(args: dict, ctx: ToolContext) -> dict:
    drug = (args.get("drug") or "").strip().lower()
    slot = args.get("slot")
    taken = bool(args.get("taken"))
    day = now_ist().date() - timedelta(days=1 if args.get("day") == "yesterday" else 0)
    if slot not in {s.value for s in DoseSlot}:
        return {"saved": False, "error": "slot must be morning, afternoon or night"}
    now = now_ist()
    if day == now.date() and now.hour < DOSE_DUE_HOUR[slot]:
        # Live call at 12:41: the LLM asked about tonight's Metformin and saved it as MISSED - a false missed dose
        # in the doctor's report. A dose that isn't due yet can't be missed.
        return {"saved": False, "note": f"Today's {slot} dose is not due yet.",
                "instruction_for_agent": "That dose is not due yet: don't ask about it and don't record it. Move on."}
    async with SessionLocal() as s:
        rxs = (await s.scalars(select(Prescription).where(Prescription.patient_id == ctx.patient_id, Prescription.is_active))).all()
        matches = [rx for rx in rxs if slot in rx.slots and (drug in ("all", "") or drug in rx.drug.lower() or rx.drug.lower() in drug)]
        if not matches:
            return {"saved": False, "note": f"No prescribed medicine matches '{args.get('drug')}' at {slot}.",
                    "prescribed_at_this_time": [rx.drug for rx in rxs if slot in rx.slots]}
        for rx in matches:
            stmt = insert(MedicationLog).values(
                id=uuid.uuid4(), patient_id=ctx.patient_id, prescription_id=rx.id, conversation_id=ctx.conversation_id,
                log_date=day, slot=DoseSlot(slot), taken=taken,
            ).on_conflict_do_update(
                index_elements=["prescription_id", "log_date", "slot"],
                set_={"taken": taken, "conversation_id": ctx.conversation_id},
            )
            await s.execute(stmt)
        await s.commit()
    result = {"saved": True, "medicines": [rx.drug for rx in matches], "taken": taken}
    if not taken:
        result["instruction_for_agent"] = (
            "Do NOT tell them to take a double dose or to take it late unless the doctor's instructions say so. "
            "Gently remind them to take the next dose at the usual time, and note it for the doctor."
        )
    return result


async def _log_symptom(args: dict, ctx: ToolContext) -> dict:
    description = (args.get("description") or "").strip()
    if not description or re.match(r"(no|none|nothing|not any|patient (has|reports) no)\b", description, re.I):
        return {"saved": False, "note": "Nothing to record: the patient has no symptom."}
    severity = args.get("severity") if args.get("severity") in {s.value for s in Severity} else "moderate"
    matches = [m for m in danger_words.scan(description) if not m.negated]
    async with SessionLocal() as s:
        symptom = Symptom(patient_id=ctx.patient_id, conversation_id=ctx.conversation_id, description=description,
                          category=matches[0].category if matches else None, severity=Severity(severity))
        s.add(symptom)
        await s.flush()
        symptom_id = symptom.id
        level = max([m.level for m in matches] + [{"severe": 2, "moderate": 1}.get(severity, 0)])
        if level:
            await raise_alert(s, patient_id=ctx.patient_id, level=level, reason=f"Patient reports: {description} ({severity})",
                              source=AlertSource.danger_words if matches else AlertSource.agent,
                              dedupe_key=f"symptom:{matches[0].category if matches else description[:60]}:{ctx.conversation_id}",
                              conversation_id=ctx.conversation_id)
        await s.commit()
    await invalidate_context(ctx.patient_id)
    result = {"saved": True, "alert_level": level, "symptom_id": str(symptom_id), "description": description,
              "danger_category": matches[0].category if matches else None}
    if level >= 3:
        ctx.emergency = True
        result["instruction_for_agent"] = EMERGENCY_INSTRUCTION
    elif level == 2:
        result["instruction_for_agent"] = "Tell the patient you have informed their doctor right away and ask them to rest."
    return result


async def _create_doctor_ticket(args: dict, ctx: ToolContext) -> dict:
    question = (args.get("question") or "").strip()
    # after_guide_check is NOT trusted on its own (live call: the LLM set it on its first try and skipped the guide);
    # code knows whether the guide was really checked for this patient turn.
    if ctx.guide_search_turn != ctx.patient_turn and not ctx.med_change_asked:
        # Live call: "can I eat sweets at a function?" went straight to the doctor although the clinic guide answers it.
        # Code checks the guide first (keyword match = clearly the same topic) before bothering the doctor.
        async with SessionLocal() as s:
            context = await get_patient_context(s, ctx.patient_id)
        conditions, drugs = context["patient"]["conditions"], [p["drug"] for p in context["prescriptions"]]
        hits = health_guide.topic_matches(question, conditions, drugs)[:3]
        if hits:   # clearly a guide topic: show those entries plus the closest ones by meaning
            patient_words = next((t for who, t in reversed(ctx.recent_lines) if who == "patient"), "")
            near = await asyncio.to_thread(health_guide.retrieve, question, patient_words, conditions, drugs)
            hits += [e for e, _ in near if e not in hits]
            ctx.guide_search_turn = ctx.patient_turn
            return {"ticket_created": False, "guide_answers": [_guide_answer(e, conditions) for e in hits[:5]],
                    "instruction_for_agent": "The clinic guide may already answer this. If one of these really answers "
                    "the question, say ONLY that answer, in at most two short sentences. If none does, call "
                    "create_doctor_ticket again with after_guide_check=true."}
    async with SessionLocal() as s:
        s.add(Ticket(patient_id=ctx.patient_id, conversation_id=ctx.conversation_id, question=args.get("question", "").strip()))
        await s.commit()
    await invalidate_context(ctx.patient_id)
    return {"ticket_created": True, "instruction_for_agent": "Tell the patient their question has been sent to the doctor, who will reply soon."}


async def _escalate(args: dict, ctx: ToolContext) -> dict:
    level = int(args.get("level", 1))
    async with SessionLocal() as s:
        alert = await raise_alert(s, patient_id=ctx.patient_id, level=level, reason=args.get("reason", "Agent escalation"),
                                  source=AlertSource.agent, dedupe_key=f"agent:{ctx.conversation_id}",
                                  conversation_id=ctx.conversation_id)
        await s.commit()
    result = {"escalated": True, "level": level, "new_alert": alert is not None}
    if level >= 3:
        ctx.emergency = True
        result["instruction_for_agent"] = EMERGENCY_INSTRUCTION
    return result


def _guide_answer(e: health_guide.Entry, conditions: list[str]) -> dict:
    """One guide entry with the answer chosen IN CODE for this patient's conditions (health_guide.answer_for)."""
    answer, for_whom = health_guide.answer_for(e, conditions)
    out = {"topic": e.question, "answer": answer, "answer_is_for": for_whom,
           **({"also_send_to_doctor": True} if e.ask_doctor_too else {})}
    if e.steps:   # a how-to: on a call it is given one step at a time
        out |= {"how_to_id": e.id, "steps": list(e.steps), "stop_if": e.stop_if}
    return out


async def _search_health_guide(args: dict, ctx: ToolContext) -> dict:
    question = (args.get("question") or "").strip()
    async with SessionLocal() as s:
        context = await get_patient_context(s, ctx.patient_id)
    ctx.guide_search_turn = ctx.patient_turn
    ctx.guide_answers = []
    patient_words = next((t for who, t in reversed(ctx.recent_lines) if who == "patient"), "")
    no_answer = {"found": False, "instruction_for_agent": "The clinic guide has no answer to this. Call create_doctor_ticket "
                                                          "with the question and tell the patient the doctor will reply."}
    if ctx.med_change_asked:
        return no_answer   # changing a medicine is the doctor's decision, never a guide answer (the judge heard it)
    told = {e["doctor_reply_told"].strip().lower() for e in ctx.events if "doctor_reply_told" in e}
    if question.lower() in told:
        # eval run: after telling the doctor's banana reply, the LLM looked it up too and added its own fruit advice
        return {"found": False, "instruction_for_agent": "Their doctor already answered this and you have told them. "
                                                         "Don't add anything to the doctor's answer."}
    hits = await asyncio.to_thread(
        health_guide.retrieve, question, patient_words, context["patient"]["conditions"],
        [p["drug"] for p in context["prescriptions"]])
    if not hits:
        return no_answer
    candidates = [_guide_answer(e, context["patient"]["conditions"]) for e, _ in hits]
    ctx.guide_answers = [c["answer"] for c in candidates]   # the judge checks the reply doesn't contradict these
    result = {
        "found": True,
        "candidates": candidates,
        "instruction_for_agent": "These are the closest entries in the clinic guide; maybe none of them fits. Each answer "
                                 "is already the one for THIS patient's conditions - never change it or add another "
                                 "patient's advice. If one really answers the patient's question, say ONLY that answer, in their language, in at "
                                 "most two short sentences, adding nothing of your own (if it has also_send_to_doctor, "
                                 "also call create_doctor_ticket; if it has how_to_id and they want to learn how to do it, "
                                 "give its steps ONE at a time, waiting after each step until they have done it, and "
                                 "stop if its stop_if happens). If none "
                                 "really answers it, don't guess: call "
                                 "create_doctor_ticket and tell them the doctor will reply.",
    }
    if context.get("doctor_notes"):
        # browser call: the doctor's "he shouldn't eat dosa" lost to the guide's "one or two dosas is a good breakfast"
        result["doctor_notes_for_this_patient"] = context["doctor_notes"]
        result["instruction_for_agent"] = ("FIRST check doctor_notes_for_this_patient: if one is about this question, "
                                           "say what the note says instead of the guide. " + result["instruction_for_agent"])
    log.info("Health guide: %r / %r -> %s", question, patient_words[:60], [(e.id, sc) for e, sc in hits])
    return result


async def _schedule_callback(args: dict, ctx: ToolContext) -> dict:
    minutes = max(5, min(1440, int(args.get("minutes_from_now", 60))))
    when = datetime.now(timezone.utc) + timedelta(minutes=minutes)
    async with SessionLocal() as s:
        s.add(Conversation(patient_id=ctx.patient_id, channel=Channel.voice_outbound, status=ConversationStatus.scheduled,
                           scheduled_for=when, started_at=when, summary=f"Callback: {args.get('reason', '')}"))
        await s.commit()
    return {"scheduled": True, "at": when.astimezone(IST).strftime("%I:%M %p")}


_HANDLERS = {
    "verify_identity": _verify_identity,
    "record_consent": _record_consent,
    "get_patient_context": _get_patient_context,
    "log_reading": _log_reading,
    "log_medication": _log_medication,
    "log_symptom": _log_symptom,
    "create_doctor_ticket": _create_doctor_ticket,
    "escalate": _escalate,
    "search_health_guide": _search_health_guide,
    "schedule_callback": _schedule_callback,
}


def tool_result_json(result: dict) -> str:
    return json.dumps(result, ensure_ascii=False, default=str)
