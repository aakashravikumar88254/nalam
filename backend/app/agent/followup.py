"""Follow-up like a nurse, stored in the database: symptom assessments (with the SBAR note for the doctor), how an
earlier symptom is today, doctor replies passed on, and care notes about the person. Used by the voice flow and the
summarizer; no LLM here - the outcome of an assessment is decided by safety/assessment.decide()."""

import logging
import uuid
from datetime import datetime, timezone

from sqlalchemy import select

from app import care_plans
from app.agent.tools import ToolContext
from app.db import SessionLocal
from app.models import AlertSource, CareNote, Conversation, Severity, Symptom, SymptomStatus, Ticket
from app.safety import assessment
from app.services.context import get_patient_context, invalidate_context
from app.services.escalation import raise_alert

log = logging.getLogger("followup")
MAX_CARE_NOTES = 12


async def save_assessment(ctx: ToolContext, category: str, answers: dict, symptom_id: uuid.UUID | None = None) -> dict:
    """Store a finished symptom check and raise the alert code decides on. Returns the outcome for the flow."""
    now = datetime.now(timezone.utc)
    async with SessionLocal() as s:
        context = await get_patient_context(s, ctx.patient_id)
        checklist = assessment.checklist(care_plans.plan_of(context), category, context.get("usual_signs") or ())
        outcome = assessment.decide(checklist, answers.get("red_flags_present") or [], answers.get("how_bad", "mild"),
                                    bool(answers.get("happening_now")), answers.get("trend", "new"))
        note = assessment.sbar(context["patient"], checklist.label, answers, outcome, context["last_7_days_readings"])
        symptom = await s.get(Symptom, symptom_id) if symptom_id else None
        if symptom is None:  # the symptom row from this call (log_symptom / danger words), or a new one
            symptom = await s.scalar(select(Symptom).where(Symptom.conversation_id == ctx.conversation_id)
                                     .order_by(Symptom.reported_at.desc()).limit(1))
            if symptom is None or (symptom.assessment or {}).get("category") not in (None, category):
                symptom = Symptom(patient_id=ctx.patient_id, conversation_id=ctx.conversation_id,
                                  description=(answers.get("what_it_feels_like") or checklist.label)[:500], category=None,
                                  severity=Severity.mild)
                s.add(symptom)
        how_bad = answers.get("how_bad") if answers.get("how_bad") in {v.value for v in Severity} else "mild"
        if outcome.level >= 3:
            how_bad = "severe"
        elif outcome.level == 2 and how_bad == "mild":
            how_bad = "moderate"
        symptom.severity = Severity(how_bad)
        symptom.status = SymptomStatus.open
        symptom.last_checked_at = now
        symptom.assessment = {"category": category, "answers": answers, "level": outcome.level, "reason": outcome.reason,
                              "sbar": note, "checked_at": now.isoformat()}
        await raise_alert(s, patient_id=ctx.patient_id, level=outcome.level,
                          reason=f"Symptom check - {checklist.label}: {outcome.reason}",
                          source=AlertSource.danger_words if outcome.level >= 3 else AlertSource.agent,
                          dedupe_key=f"assessment:{category}:{ctx.conversation_id}", conversation_id=ctx.conversation_id,
                          details={"sbar": note, "category": category, "detector": "assessment"},
                          notify_family=outcome.notify_family)
        await s.commit()
        symptom_id = symptom.id
    # the signs this check found are handled: the judge, which re-reads the last lines, must not raise them again
    ctx.events.append({"safety": "assessment", "category": category, "red_flags": answers.get("red_flags_present") or []})
    await invalidate_context(ctx.patient_id)
    if outcome.level >= 3:
        ctx.emergency = True
    ctx.events.append({"assessment": category, "level": outcome.level, "reason": outcome.reason})
    log.info("Symptom check %s -> level %s (%s)", category, outcome.level, outcome.reason)
    return {"level": outcome.level, "reason": outcome.reason, "symptom_id": str(symptom_id), "sbar": note,
            "tell_108": outcome.tell_108, "family_told": outcome.notify_family}


async def update_symptom(ctx: ToolContext, symptom_id: uuid.UUID, status: str, patient_said: str = "") -> dict:
    """How is an earlier symptom today? gone | better | same | worse. 'worse' tells the doctor at once."""
    now = datetime.now(timezone.utc)
    async with SessionLocal() as s:
        symptom = await s.get(Symptom, symptom_id)
        if symptom is None or symptom.patient_id != ctx.patient_id:
            return {"saved": False, "error": "unknown symptom"}
        symptom.last_checked_at = now
        symptom.status = {"gone": SymptomStatus.gone, "better": SymptomStatus.better}.get(status, SymptomStatus.open)
        if status == "gone":
            symptom.resolved_at = now
        history = list((symptom.assessment or {}).get("follow_ups", []))
        history.append({"at": now.isoformat(), "status": status, "said": patient_said[:200]})
        symptom.assessment = {**(symptom.assessment or {}), "follow_ups": history}
        if status == "worse":
            await raise_alert(s, patient_id=ctx.patient_id, level=2,
                              reason=f"Earlier symptom is WORSE: {symptom.description[:120]}", source=AlertSource.agent,
                              dedupe_key=f"followup_worse:{symptom.id}:{ctx.conversation_id}",
                              conversation_id=ctx.conversation_id, details={"patient_said": patient_said[:200]})
        description = symptom.description
        await s.commit()
    await invalidate_context(ctx.patient_id)
    ctx.events.append({"follow_up": description, "status": status})
    return {"saved": True, "status": status, "symptom": description}


async def mark_reply_told(ctx: ToolContext, ticket_id: uuid.UUID) -> dict:
    async with SessionLocal() as s:
        ticket = await s.get(Ticket, ticket_id)
        if ticket is None or ticket.patient_id != ctx.patient_id:
            return {"saved": False}
        ticket.reply_told_at = datetime.now(timezone.utc)
        question = ticket.question
        await s.commit()
    await invalidate_context(ctx.patient_id)
    ctx.events.append({"doctor_reply_told": question})
    return {"saved": True}


async def save_care_notes(patient_id: uuid.UUID, conversation_id: uuid.UUID | None, notes: list[str]) -> int:
    """Add new facts about the person (from the call summary). Duplicates are skipped; only the newest
    MAX_CARE_NOTES stay active."""
    notes = [n.strip()[:200] for n in notes or [] if isinstance(n, str) and n.strip()]
    if not notes:
        return 0
    added = 0
    async with SessionLocal() as s:
        active = (await s.scalars(select(CareNote).where(CareNote.patient_id == patient_id, CareNote.is_active)
                                  .order_by(CareNote.created_at.desc()))).all()
        known = {n.note.lower() for n in active}
        for note in notes[:3]:
            if note.lower() not in known:
                s.add(CareNote(patient_id=patient_id, conversation_id=conversation_id, note=note))
                known.add(note.lower())
                added += 1
        for old in active[max(0, MAX_CARE_NOTES - added):]:
            old.is_active = False
        await s.commit()
    if added:
        await invalidate_context(patient_id)
    return added


async def save_care_answer(ctx: ToolContext, q: care_plans.Question, answer: str, concern: bool,
                           level: int = 0) -> None:
    """The answer to one of the doctor's care-plan questions, kept on the conversation (the doctor sees it; the next call
    compares with it). A worrying answer also goes to the doctor: level from the warning sign it means, else 1."""
    async with SessionLocal() as s:
        conv = await s.get(Conversation, ctx.conversation_id)
        if conv is not None:
            entry = {"id": q.id, "ask": q.ask, "answer": answer[:300], "concern": concern,
                     "at": datetime.now(timezone.utc).isoformat()}
            conv.care_answers = [a for a in conv.care_answers or [] if a.get("id") != q.id] + [entry]
        if concern:
            await raise_alert(s, patient_id=ctx.patient_id, level=max(1, level),
                              reason=f"Doctor's question - {q.ask}: \"{answer[:160]}\"",
                              source=AlertSource.agent, dedupe_key=f"care_answer:{q.id}:{ctx.conversation_id}",
                              conversation_id=ctx.conversation_id, details={"question": q.id, "concern_if": q.concern_if})
        await s.commit()
    await invalidate_context(ctx.patient_id)
    ctx.events.append({"care_answer": q.id, "answer": answer, "concern": concern})


async def agent_wanted_emergency(ctx: ToolContext, sentence: str) -> None:
    """The LLM tried to tell the patient to call 108 although code decided no emergency. Its sentence is dropped, but
    it may have noticed something the checks missed: send the doctor an SMS (level 2) with what the patient said."""
    said = next((t for who, t in reversed(ctx.recent_lines) if who == "patient"), "")
    async with SessionLocal() as s:
        await raise_alert(s, patient_id=ctx.patient_id, level=2,
                          reason=f"Agent wanted to send the patient to emergency - please check (patient said: \"{said[:160]}\")",
                          source=AlertSource.agent, dedupe_key=f"agent_emergency:{ctx.conversation_id}",
                          conversation_id=ctx.conversation_id, details={"agent_sentence": sentence[:300]})
        await s.commit()


async def save_voice_note(ctx: ToolContext, kind: str, signs: list[str], heard: str = "", talk_style: str = "",
                          level: int = 0, reason: str = "") -> None:
    """How the patient sounded (speech-to-speech bot): stored on the call for the next calls (voice_history) and, when
    code decided level >= 1, as an alert for the doctor. kind: "concern" (during the call) | "end" (summary at the end)."""
    from app.models import Conversation
    entry = {"kind": kind, "signs": signs, "heard": heard[:200], "at": datetime.now(timezone.utc).isoformat()}
    if talk_style:
        entry["talk_style"] = talk_style[:200]
    if level:
        entry["level"] = level
    async with SessionLocal() as s:
        conv = await s.get(Conversation, ctx.conversation_id)
        conv.voice_notes = [*(conv.voice_notes or []), entry]
        if level >= 1:
            await raise_alert(s, patient_id=ctx.patient_id, level=level, reason=f"How they sounded on the call: {reason}",
                              source=AlertSource.danger_words if level >= 3 else AlertSource.agent,
                              dedupe_key=f"voice:{ctx.conversation_id}", conversation_id=ctx.conversation_id,
                              details={"detector": "voice_tone", "signs": signs, "heard": heard[:200]})
        await s.commit()
    await invalidate_context(ctx.patient_id)
    if level >= 3:
        ctx.emergency = True
    ctx.events.append({"voice": kind, "signs": signs, "level": level})


async def gate_gave_up(ctx: ToolContext, kind: str, sentence: str) -> None:
    """Nalam Live's output gate stopped the same kind of sentence MAX_STOPS times and let it pass (a rule that keeps
    firing on the model's own correction): the doctor reviews what was said (level 1, in the report)."""
    async with SessionLocal() as s:
        await raise_alert(s, patient_id=ctx.patient_id, level=1,
                          reason=f"Safety check '{kind}' kept firing and was let through - please review the call",
                          source=AlertSource.agent, dedupe_key=f"gate_gave_up:{kind}:{ctx.conversation_id}",
                          conversation_id=ctx.conversation_id, details={"agent_sentence": sentence[:300]})
        await s.commit()


# ---------- one up-to-date profile instead of a growing pile of notes ----------
PROFILE_AT = 6      # rewrite once this many notes written by calls are active
PROFILE_MAX = 6     # notes in the rewritten profile

PROFILE_PROMPT = """You keep the short profile a nurse reads before phoning a patient. Below are notes from
earlier calls (newest first, with dates) and how the patient talked on recent calls. Rewrite them into at most
{max} short notes in English:
- merge notes that say the same thing; when two disagree, keep the NEWER one;
- keep only facts that are in the notes - never add, guess or diagnose anything;
- a talking habit becomes a note only if it shows up on 2 or more calls (e.g. "prefers short questions");
- no readings, symptoms or medicines.
Answer with JSON only: {{"profile": ["...", "..."]}}

NOTES
{notes}

HOW THEY TALKED ON RECENT CALLS
{styles}"""


def _profile_input(notes: list[CareNote], voice_history: list[dict]) -> str:
    return PROFILE_PROMPT.format(
        max=PROFILE_MAX,
        notes="\n".join(f"- {n.created_at:%d %b %Y}: {n.note}" for n in notes),
        styles="\n".join(f"- {v['date']}: {v['talk_style']}" for v in voice_history if v.get("talk_style")) or "- none")


def parse_profile(text: str, max_notes: int = PROFILE_MAX) -> list[str] | None:
    import json
    import re
    m = re.search(r"\{.*\}", text or "", re.S)
    try:
        items = json.loads(m.group(0)).get("profile") if m else None
    except (ValueError, AttributeError):
        return None
    if not isinstance(items, list):
        return None
    out = [i.strip()[:200] for i in items if isinstance(i, str) and i.strip()]
    return out[:max_notes] or None


async def consolidate_profile(patient_id: uuid.UUID) -> bool:
    """Rewrite the notes written by calls into one short profile (doctor's own notes are never touched). Old notes are
    kept in the database (is_active=False), so nothing is lost and the doctor can see the history. Runs after the call
    summary once PROFILE_AT call notes are active; if the LLM is unavailable or answers badly, nothing changes."""
    from app.agent.llm import LLM, LLMUnavailable
    async with SessionLocal() as s:
        notes = (await s.scalars(select(CareNote).where(CareNote.patient_id == patient_id, CareNote.is_active,
                                                        CareNote.source != "doctor")
                                 .order_by(CareNote.created_at.desc()))).all()
        if len(notes) < PROFILE_AT:
            return False
        context = await get_patient_context(s, patient_id)
        try:
            msg, _ = await LLM(prefer="gemini").chat(
                [{"role": "user", "content": _profile_input(notes, context.get("voice_history") or [])}],
                temperature=0.0, max_tokens=600)
        except LLMUnavailable as e:
            log.warning("profile not rewritten: %s", e)
            return False
        profile = parse_profile(msg.content)
        if not profile or len(profile) > len(notes):
            log.warning("profile not rewritten: unusable answer")
            return False
        for n in notes:
            n.is_active = False
        for text in profile:
            s.add(CareNote(patient_id=patient_id, note=text, source="profile"))
        await s.commit()
    await invalidate_context(patient_id)
    log.info("profile rewritten: %d notes -> %d", len(notes), len(profile))
    return True
