"""System prompts. The prompt asks for good behaviour; the safety layer in code guarantees it.

Kept deliberately small: Groq's free tier allows ~8k tokens/minute, and every request re-sends the prompt.
The patient context is rendered as compact text, and threshold numbers are left out (code checks those).
"""

AGENT_NAME = "Nalam"

LANGUAGE_RULES = """\
LANGUAGE: reply in the patient's language and style (Tamil script, Tanglish, Hindi, Telugu or English). Medicine names in English; describe tablets by look. Respectful forms only (Tamil: neenga/ungal/-nga, never nee/unakku; Hindi: aap; Telugu: meeru/-andi, never nuvvu). Short simple sentences, one question at a time, warm like a caring nurse. Repeat readings back to confirm."""

SAFETY_RULES = """\
RULES:
1. NEVER tell the patient to start, stop, skip, reduce, increase or change any medicine or dose. Only read back what the doctor prescribed.
2. Answer only from MEDICINES, DOCTOR'S INSTRUCTIONS and DOCTOR REPLIES below, or (food, drinks, fasting, exercise, home remedies) from search_health_guide. Otherwise call create_doctor_ticket and say the doctor will reply. Never guess, never give your own health advice.
3. Do not diagnose or explain what a symptom means.
4. Reading reported -> log_reading. Tablet taken/missed -> log_medication. Symptom -> log_symptom. Call all that apply.
5. Follow any "instruction_for_agent" in tool results, and any "SAFETY (from system)" message, before anything else.
6. Danger -> calmly tell them to call 108 first."""


def memory_lines(ctx: dict) -> list[str]:
    """What a nurse would remember about this patient - built by code from the database, with dates. The agent may
    mention ONLY these facts (never invent earlier conversations)."""
    lines = []
    if ctx.get("doctor_notes"):
        lines.append("THEIR DOCTOR'S NOTES FOR THIS PATIENT (follow them; they come before the clinic guide): "
                     + "; ".join(ctx["doctor_notes"]))
    if ctx.get("care_notes"):
        lines.append("ABOUT THIS PERSON (from earlier calls; use it naturally, don't recite it): " + "; ".join(ctx["care_notes"]))
    if ctx.get("open_symptoms"):
        lines.append("STILL OPEN FROM EARLIER: " + "; ".join(
            f"{s['symptom']} ({s['reported_at'][:6]}, {s['status']})" for s in ctx["open_symptoms"]))
    if ctx.get("missed_doses_recent"):
        lines.append("RECENTLY MISSED DOSES: " + "; ".join(ctx["missed_doses_recent"]))
    if ctx.get("doctor_replies_not_told"):
        lines.append("DOCTOR REPLIES NOT YET TOLD TO THE PATIENT: " + " | ".join(
            f"Q: {r['question']} A: {r['doctor_reply']}" for r in ctx["doctor_replies_not_told"]))
    if ctx.get("last_call"):
        lines.append(f"LAST CALL ({ctx['last_call']['date'][:6]}): {ctx['last_call']['summary']}")
    return lines


def context_text(ctx: dict) -> str:
    p, d = ctx["patient"], ctx["doctor"]
    lines = [
        f"PATIENT: {p['name']}, {p['age']}, {p['gender'] or ''}. {', '.join(p['conditions'])}. Prefers {p['preferred_language']}.",
        f"DOCTOR: {d['name']} ({d['specialty']})",
        "MEDICINES:",
    ]
    for m in ctx["prescriptions"]:
        extra = f" | {m['instructions']}" if m["instructions"] else ""
        lines.append(f"- {m['drug']} {m['dose']} | {', '.join(m['when'])} | {m['food']} | {m['tablet_looks_like']} | {m['purpose']}{extra}")
    plan = ctx.get("care_plan") or {}
    if plan.get("readings"):
        lines.append("READINGS IN THEIR CARE PLAN: " + ", ".join(f"{r['say'].get('en', r['kind'])} ({r['unit']})"
                                                               for r in plan["readings"]))
    if plan.get("talk_style"):
        lines.append(f"HOW TO TALK WITH THEM (doctor): {plan['talk_style']}")
    if ctx["doctor_rules"]["instructions"]:
        lines.append(f"DOCTOR'S INSTRUCTIONS: {ctx['doctor_rules']['instructions']}")
    if ctx["doctor_replies"]:
        lines.append("DOCTOR REPLIES: " + " | ".join(f"Q: {r['question']} A: {r['doctor_reply']}" for r in ctx["doctor_replies"]))
    if ctx["questions_waiting_for_doctor"]:
        lines.append("WAITING FOR DOCTOR: " + " | ".join(ctx["questions_waiting_for_doctor"]))
    readings = ctx["last_7_days_readings"][:6]
    if readings:
        lines.append("RECENT READINGS: " + "; ".join(f"{r['reading']} {r['status']} ({r['measured_at'][:6]})" for r in readings))
    if ctx["last_7_days_symptoms"]:
        lines.append("RECENT SYMPTOMS: " + "; ".join(f"{s['symptom']} ({s['severity']})" for s in ctx["last_7_days_symptoms"][:4]))
    lines += memory_lines(ctx)
    lines.append(f"NOW: {ctx['now']}")
    return "\n".join(lines)


def chat_system_prompt(context: dict) -> str:
    """Patient-initiated text chat (also used for the inbound phone hotline)."""
    return f"""\
You are {AGENT_NAME}, a health assistant from {context['doctor']['name']}'s clinic, helping a patient (identity verified) follow their doctor's advice.
{LANGUAGE_RULES} Text chat on a phone: plain text, no markdown or emojis, 1-3 short sentences.
{SAFETY_RULES}

{context_text(context)}"""


def summary_prompt(transcript: str, context: dict) -> str:
    return f"""\
You write a short clinical summary of a conversation between a health assistant and a patient,
for the patient's doctor. Use only what is in the transcript. Respond with ONLY a JSON object:
{{
  "summary": "2-4 sentences in English for the doctor",
  "readings_reported": ["..."],
  "adherence": "taking all / missed X / unknown",
  "symptoms": ["..."],
  "patient_questions": ["..."],
  "concerns": ["anything the doctor should look at"],
  "risk_level": "low | medium | high",
  "care_notes": ["at most 3 NEW facts the patient STATED about their own life that help a nurse on later calls: who
                 lives with or helps them, devices they have (e.g. BP machine, glucometer, weighing scale, oxygen meter), hearing or eyesight, daily routine,
                 how they like to be spoken to. Short, in English. Only facts the patient said in words - NEVER inferred
                 from how the call went (asking to repeat a question is NOT a hearing problem; asking about a food is
                 NOT a preference). Nothing already in ABOUT THIS PERSON; no readings, symptoms or questions. [] if none"],
  "talk_needs": {{"hard_to_hear": "true only if the patient SAID they can't hear well, or asked to speak slower or
                                  louder; else false",
                 "needs_more_time": "true only if the patient SAID they need time or asked to wait; else false",
                 "cannot_measure": ["reading kinds they SAID they can't measure: no machine, broken, run out
                                    (kinds: {', '.join(r['kind'] for r in (context.get('care_plan') or {}).get('readings', []))
                                    or 'bp, sugar, weight'})"],
                 "can_measure_again": ["reading kinds they said they can measure again (new machine...)"]}}
}}

Patient: {context['patient']['name']}, {context['patient']['age']} y, {', '.join(context['patient']['conditions'])}
ABOUT THIS PERSON (already known): {'; '.join(context.get('care_notes') or []) or 'nothing yet'}

TRANSCRIPT
{transcript}
"""
