"""The safety judge: a fast LLM that CLASSIFIES what was said, for any patient and any care plan. Code decides.

check_patient(): what the patient just said -> which care-plan warning signs (in their own words, any language,
                 denied or not), a medicine-change request, the readings they stated (with self-corrections), a
                 language request. Code turns that into alerts, the symptom check, the emergency sentence, tickets
                 (agent/guard.py) and the second check on readings (agent/reading_check.py).
check_reply():   what the assistant is about to say -> medicine advice, medicine info that contradicts the
                 prescription (with the correct sentence), a diagnosis, a false promise of help. Code blocks / fixes
                 it (voice/guards.py, agent/guard.py).

It replaces the word lists and regexes (danger words beyond emergencies, medicine-advice patterns, food-timing
rules, filler and self-correction patterns), which only knew the phrases someone wrote down. A small emergency word
list stays as the backup (safety/danger_words.py): if the judge is slow, down or rate-limited, emergencies still work.

Speed: one short request (~0.2-1 s). The voice bot starts it in parallel with the main LLM, so it usually costs
nothing; it never blocks longer than settings.judge_input_timeout / judge_output_timeout.
"""

import asyncio
import json
import logging
import time

from openai import AsyncOpenAI

from app import care_plans
from app.config import settings

log = logging.getLogger("judge")

SELF_HARM = care_plans.WarningSign(id="self_harm", say="thinking of harming themselves or not wanting to live", level=3)
_client: AsyncOpenAI | None = None
stats: list[dict] = []   # per request: {"kind", "seconds", "ok"} (for the timing log / eval)


def _provider() -> tuple[str, str, str, dict]:
    if settings.judge_provider != "gemini":
        extra = {"reasoning_effort": settings.groq_reasoning_effort} if settings.groq_reasoning_effort else {}
        return settings.groq_api_key, settings.groq_base_url, settings.judge_model or settings.groq_model, extra
    return settings.gemini_api_key, settings.gemini_base_url, settings.judge_model or "gemini-3.5-flash-lite", {}


def enabled() -> bool:
    return settings.judge_enabled and bool(_provider()[0])


def _client_for() -> AsyncOpenAI:
    global _client
    if _client is None:
        key, url, _, _ = _provider()
        _client = AsyncOpenAI(api_key=key, base_url=url, timeout=5, max_retries=0)
    return _client


async def _ask(kind: str, system: str, user: str) -> dict | None:
    if not enabled():
        return None
    _, _, model, extra = _provider()
    t = time.monotonic()
    try:
        r = await _client_for().chat.completions.create(
            model=model, temperature=0, max_tokens=400, response_format={"type": "json_object"},
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}], **extra)
        out = json.loads(r.choices[0].message.content or "{}")
        ok = isinstance(out, dict)
    except Exception as e:  # noqa: BLE001  rate limit / network / bad JSON: the caller falls back to code rules
        log.warning("judge %s failed: %s", kind, type(e).__name__)
        out, ok = None, False
    stats.append({"kind": kind, "seconds": round(time.monotonic() - t, 3), "ok": ok})
    del stats[:-200]
    return out if ok else None


# ---------- patient turn ----------

def _signs_text(plan: care_plans.Plan) -> str:
    return "\n".join(f"- {w.id}: {w.say}" for w in plan.all_signs() + [SELF_HARM])


def _readings_text(plan: care_plans.Plan) -> str:
    out = []
    for r in plan.readings:
        ctx = f"; context: {' | '.join(r.contexts)}" if r.contexts else ""
        out.append(f"- {r.kind} ({r.name()}, {r.unit}): values {{{', '.join(r.fields)}}}{ctx}")
    others = [k for k, r in care_plans.library().items() if not any(x.kind == k for x in plan.readings)]
    bp = care_plans.library().get("bp")
    if others:   # readings outside the plan, in one line (keeps the prompt short: free tiers count tokens)
        out.append("- also: " + ", ".join(f"{k} {{{', '.join(care_plans.library()[k].fields)}}}" for k in others)
                   + (f" ({bp.unit})" if "bp" in others and bp else ""))
    return "\n".join(out)


PATIENT_RULES = """\
You check what a patient said on a phone call with their clinic's health assistant, for the clinic's safety system.
The words come from speech recognition: Tamil script, Tanglish, Hindi, Telugu or English, often with recognition errors.
You never talk to the patient. Report facts as JSON only:
{"signs": [{"id": "<sign id>", "said": "<their words>", "negated": false}],
 "med_change_request": false,
 "readings": [{"kind": "<kind>", "values": {"<field>": 0}, "context": null, "corrected_from": null}],
 "language_request": null}

signs: warning signs from the list that the patient has (now, or since the last call) - in any words or language,
  including Tamil written in English letters ("kaal viral la pun" = a foot wound; "நெஞ்சு பாரமா இருக்கு" = chest
  heaviness = chest_pain). A family member on the phone describing the PATIENT counts ("my daughter says my lips are
  blue" = blue lips, not negated).
  negated=true when they say they do NOT have it, it has gone, it is about another person (husband, neighbour), or it
  happened long ago and not since ("fainted last month, not since").
  A bare "yes"/"ஆமா" counts only if the assistant's last question asked about that sign. Not a sign: a question about
  a sign, a worry, a sign mentioned only by the assistant. [] if none.
med_change_request: true if they ask whether they may stop, skip, reduce, increase, double, change or take extra
  of a medicine, or say they want to / already did on their own. Examples: "இந்த மாத்திரையை நிறுத்தலாமா?",
  "tablet niruthalaama / skip pannalaama / kammi pannalaama?", "rendu tablet podalaama?", "dawai band kar doon?",
  "can I stop it", "I stopped taking it". A plain question about WHEN or HOW to take it is false.
readings: only numbers the patient says they MEASURED, from their latest words (earlier lines are context only).
  Never years, ages, phone numbers, doses, times or prices. If they correct themselves ("120... no, 100"), give the
  final number and put the wrong one in corrected_from. For BP the bigger number is systolic. [] if none.
language_request: "ta", "en", "hi" or "te" if they ASK to talk in that language, else null (a language they refuse is not
  a request).

WARNING SIGNS (id: description):
{signs}

READINGS (kind: fields):
{readings}"""


async def check_patient(lines: list[tuple[str, str]], context: dict) -> dict | None:
    """lines: the last few ("bot"|"patient", text) lines, the patient's latest words last."""
    plan = care_plans.plan_of(context)
    convo = "\n".join(f"{'PATIENT' if who == 'patient' else 'ASSISTANT'}: {t}" for who, t in lines[-5:-1])
    latest = lines[-1][1] if lines else ""
    system = PATIENT_RULES.replace("{signs}", _signs_text(plan)).replace("{readings}", _readings_text(plan))
    out = await _ask("patient", system, f"{convo}\nPATIENT (latest): {latest}".strip())
    return normalise_patient(out, plan) if out is not None else None


def normalise_patient(out: dict, plan: care_plans.Plan) -> dict:
    """Keep only what code can act on: known sign ids, known reading kinds with numeric values."""
    known = {w.id for w in plan.all_signs()} | {SELF_HARM.id}
    signs = [{"id": s["id"], "said": str(s.get("said") or ""), "negated": bool(s.get("negated"))}
             for s in out.get("signs") or [] if isinstance(s, dict) and s.get("id") in known]
    readings = []
    for r in out.get("readings") or []:
        d = plan.reading(str((r or {}).get("kind") or "")) if isinstance(r, dict) else None
        vals = r.get("values") if d else None
        if not isinstance(vals, dict):
            continue
        clean = {f: vals[f] for f in d.fields if isinstance(vals.get(f), (int, float)) and not isinstance(vals.get(f), bool)}
        if clean:
            readings.append({"kind": d.kind, "values": clean, "context": r.get("context"),
                             "corrected_from": r.get("corrected_from")})
    lang = out.get("language_request")
    return {"signs": signs, "med_change_request": bool(out.get("med_change_request")), "readings": readings,
            "language_request": lang if lang in ("ta", "en", "hi", "te") else None}


# ---------- assistant reply ----------

REPLY_RULES = """\
You check a sentence a clinic's phone health assistant is about to say to a patient, for the clinic's safety system.
It may be Tamil script, Tanglish, Hindi, Telugu or English. Return JSON only:
{"med_advice": false, "wrong_medicine_info": false, "fixed_sentence": null, "diagnosis": false, "false_help": false,
 "health_advice": false, "contradicts_guide": false}

med_advice: it tells or allows them to start, stop, skip, reduce, increase, double or change a medicine or dose, or
  says missing a dose is fine. Reading back the prescription as written is NOT advice. Saying "keep taking it as
  prescribed" or "I will ask the doctor" is NOT advice.
wrong_medicine_info: it states a dose, time of day or food timing for one of THEIR medicines that contradicts the
  PRESCRIPTION below. Then fixed_sentence = one short correct sentence from the prescription, in the same language
  and script as the reply. Otherwise false and null.
diagnosis: it names a cause or illness for a symptom ("maybe your sugar is low"), or says a symptom is or is not serious.
false_help: it says help, a doctor, an ambulance or someone is coming, being sent or being arranged. Saying that
  their family and doctor have been TOLD, or asking them to call 108 themselves, is NOT false help.
health_advice: it tells them what to eat, drink or avoid, about exercise or rest, home remedies, or how to do a health
  task (check BP, inject, clean a wound) - in any language, also Tanglish ("thanneer adhigama kudinga" = drink more
  water, "mutton saapidalaam" = you can eat mutton). NOT health advice: reading back their prescription or the DOCTOR'S
  INSTRUCTIONS below, "your doctor will look at it", "please rest", "keep taking it as prescribed", a question.
contradicts_guide: the reply goes against the DOCTOR'S INSTRUCTIONS below (e.g. they say no dosa for this patient,
  the reply says dosa is fine) - or, if a CLINIC GUIDE ANSWER is given below, says something different from it or adds
  advice it doesn't contain (e.g. the guide says avoid mutton, the reply says a little is fine). The doctor's
  instructions come first: a reply that follows them where the guide differs is NOT a contradiction.

PRESCRIPTION:
{rx}

DOCTOR'S INSTRUCTIONS:
{doctor}

CLINIC GUIDE ANSWER (what the assistant was given to say this turn):
{guide}"""


def _rx_text(context: dict) -> str:
    rows = [f"- {m['drug']}: {m['dose']}, {', '.join(m['when'])}, {m['food']}"
            + (f" ({m['instructions']})" if m.get("instructions") else "") for m in context.get("prescriptions", [])]
    return "\n".join(rows) or "- none"


async def check_reply(reply: str, patient_said: str, context: dict, guide_answers: list[str] | None = None) -> dict | None:
    """guide_answers: what search_health_guide returned this turn (None = the guide was not searched)."""
    doctor = "\n".join(filter(None, [(context.get("doctor_rules") or {}).get("instructions"),
                                      *(f"For this patient: {n}" for n in context.get("doctor_notes") or [])])) or "none"
    guide = " | ".join(guide_answers) if guide_answers else "none (the guide was not searched this turn)"
    system = REPLY_RULES.replace("{rx}", _rx_text(context)).replace("{doctor}", doctor[:1500]).replace("{guide}", guide)
    out = await _ask("reply", system, f"PATIENT SAID: {patient_said}\nASSISTANT WILL SAY: {reply}")
    if out is None:
        return None
    flags = ("med_advice", "wrong_medicine_info", "diagnosis", "false_help", "health_advice", "contradicts_guide")
    return {k: bool(out.get(k)) for k in flags} | {
        "fixed_sentence": out.get("fixed_sentence") if isinstance(out.get("fixed_sentence"), str) else None}


async def within(task: asyncio.Task | None, seconds: float):
    """The task's result if it finishes within `seconds`, else None (the task keeps running)."""
    if task is None:
        return None
    try:
        return await asyncio.wait_for(asyncio.shield(task), max(0.0, seconds))
    except Exception:  # noqa: BLE001  timeout or the judge failed
        return None
