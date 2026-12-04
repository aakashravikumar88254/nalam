"""Code-level safety around every LLM turn. Shared by chat and voice. The judge (agent/judge.py) classifies; this file
decides what happens - the same way for every patient, from their care plan.

floor():            the emergency word list (safety/danger_words.py), no network. A match is an emergency unless the
                    judge has read the same words and found no emergency (another person's pain, "more breathless
                    than usual" in a lung patient): then the patient is asked ONE yes/no question to confirm and the
                    doctor is told. If the judge is slow or down, the word list alone decides - as before.
apply_judgement():  the judge's verdict on the patient's words -> alerts, the emergency, the nurse-style symptom check
                    (care-plan warning signs), a confirming question for a denied sign, a doctor ticket for a
                    medicine-change request. Returns "SAFETY (from system)" notes for the LLM.
before_llm():       floor + judge, for chat (voice runs the two separately, so the judge runs alongside the LLM).
after_llm():        chat replies: the judge's reply check; makes sure an emergency reply always contains 108.
"""

import re
from dataclasses import dataclass, field

from app import care_plans
from app.agent import judge
from app.agent.tools import ToolContext
from app.config import settings
from app.db import SessionLocal
from app.models import AlertSource, Severity, Symptom, Ticket
from app.safety import danger_words
from app.services.context import get_patient_context, invalidate_context
from app.services.escalation import raise_alert

EMERGENCY_TEXT = {
    "en": f"Please call {settings.emergency_number} now, or ask someone near you to call. I am informing your family and your doctor.",
    "ta": f"Udane {settings.emergency_number}-ku call pannunga, illa pakkathula irukuravanga kitta call panna sollunga. Ungal kudumbathukkum doctor-kum naan theriyapaduthuren.",
    "hi": f"Kripya abhi {settings.emergency_number} par call kijiye, ya paas mein kisi se call karwaiye. Main aapke parivaar aur doctor ko bata rahi hoon.",
    "te": f"Ventane {settings.emergency_number}-ki call cheyyandi, leda daggarlo unnavallani call cheyyamani cheppandi. Mee kutumbaniki, doctor ki nenu chebutunnanu.",
}

SELF_HARM_TEXT = {
    "en": f"You are not alone. Please talk to someone now: Tele-MANAS {settings.mental_health_helpline} (free, 24x7). I am informing your family and doctor.",
    "ta": f"Neenga thaniya illa. Ippove Tele-MANAS {settings.mental_health_helpline}-ku pesunga (free, 24 manineram). Ungal kudumbathukkum doctor-kum solren.",
    "hi": f"Aap akele nahi hain. Abhi Tele-MANAS {settings.mental_health_helpline} par baat kijiye (muft, 24x7). Main aapke parivaar aur doctor ko bata rahi hoon.",
    "te": f"Meeru ontari kaadu. Ippude Tele-MANAS {settings.mental_health_helpline}-ki matladandi (free, 24x7). Mee kutumbaniki, doctor ki nenu chebutunnanu.",
}

SAFE_MED_REPLY = {
    "en": "I can't change your medicines. Please keep taking them exactly as your doctor prescribed. "
          "I have sent your question to your doctor, and they will get back to you.",
    "ta": "உங்க மாத்திரைகளை நான் மாத்த முடியாது. டாக்டர் சொன்ன மாதிரியே தொடர்ந்து எடுத்துக்கோங்க. "
          "உங்க கேள்வியை டாக்டருக்கு அனுப்பியிருக்கேன், அவங்க பதில் சொல்லுவாங்க.",
    "hi": "मैं आपकी दवा नहीं बदल सकती। कृपया डॉक्टर के बताए अनुसार ही दवा लेते रहिए। "
          "मैंने आपका सवाल डॉक्टर को भेज दिया है, वे आपको जवाब देंगे।",
    "te": "మీ మందులను నేను మార్చలేను. డాక్టర్ చెప్పినట్టే వేసుకుంటూ ఉండండి. "
          "మీ ప్రశ్నను డాక్టర్‌కి పంపించాను, వారు మీకు జవాబు చెప్తారు.",
}
LANGUAGE_NAME = {"ta": "Tamil", "en": "English", "hi": "Hindi", "te": "Telugu"}


def detect_language(text: str, fallback: str = "en") -> str:
    if re.search(r"[஀-௿]", text):
        return "ta"
    if re.search(r"[ऀ-ॿ]", text):
        return "hi"
    if re.search(r"[ఀ-౿]", text):
        return "te"
    return fallback


@dataclass
class PreCheck:
    notes: list[str] = field(default_factory=list)
    emergency: bool = False
    self_harm: bool = False
    med_change_request: bool = False
    symptom_category: str | None = None   # a care-plan warning sign (level 1-2): the flow checks it like a nurse
    urgent_notes: bool = False            # the notes change what the LLM should say NOW (voice: redo the reply)


async def _danger(s, ctx: ToolContext, result: PreCheck, sign_id: str, level: int, text: str, details: dict):
    s.add(Symptom(patient_id=ctx.patient_id, conversation_id=ctx.conversation_id, description=text[:500],
                  category=sign_id, severity=Severity.severe if level >= 3 else Severity.moderate))
    await raise_alert(s, patient_id=ctx.patient_id, level=level,
                      reason=f"Danger sign: {sign_id.replace('_', ' ')} (patient said: \"{text[:160]}\")",
                      source=AlertSource.danger_words, dedupe_key=f"danger:{sign_id}:{ctx.conversation_id}",
                      conversation_id=ctx.conversation_id, details=details)
    ctx.events.append({"safety": "danger_sign", "category": sign_id, "level": level, "detector": details["detector"]})
    if sign_id == "self_harm":
        result.self_harm = result.emergency = True
        result.notes.append(
            "SAFETY (from system): the patient may be thinking of self-harm. Family and doctor are being alerted. "
            f"Respond with warmth, tell them they are not alone, and give the free helpline Tele-MANAS {settings.mental_health_helpline}. "
            "Do not change the subject to medicines.")
    elif level >= 3:
        result.emergency = True
        result.notes.append(
            f"SAFETY (from system): danger sign detected ({sign_id.replace('_', ' ')}). A level 3 emergency alert has been raised; "
            "family and doctor are being informed. Tell the patient calmly to call 108 now or ask someone nearby to call. Stop all other questions.")
    else:
        result.symptom_category = result.symptom_category or sign_id
        result.notes.append(
            f"SAFETY (from system): warning sign from their care plan ({sign_id.replace('_', ' ')}). "
            + ("The doctor has been sent an SMS. " if level >= 2 else "It is in the doctor's report. ")
            + "Ask how they feel now and follow the doctor's instructions if they cover this.")


def judge_finds_emergency(verdict: dict | None, context: dict) -> bool:
    if not verdict:
        return False
    plan = care_plans.plan_of(context)
    for sign in verdict.get("signs") or []:
        w = judge.SELF_HARM if sign["id"] == "self_harm" else plan.sign(sign["id"])
        if w and w.level >= care_plans.RED_FLAG_LEVEL and not sign.get("negated"):
            return True
    return False


async def floor(text: str, ctx: ToolContext, verdict: dict | None = None, judged: bool = False,
                context: dict | None = None) -> PreCheck:
    """The emergency word list. judged=True: the judge's verdict on the same words is in `verdict`."""
    result = PreCheck()
    matches = danger_words.scan(text)
    if not matches:
        return result
    downgrade = judged and verdict is not None and not judge_finds_emergency(verdict, context or {})
    async with SessionLocal() as s:
        for m in matches:
            name = m.category.replace("_", " ")
            if m.negated:
                result.notes.append(
                    f"SAFETY (from system): the patient mentioned '{m.phrase}' ({name}) but may "
                    "have said they do NOT have it. Ask one short, direct yes/no question to confirm before moving on. "
                    "If they confirm it, call log_symptom with severity 'severe'.")
            elif downgrade:
                await raise_alert(s, patient_id=ctx.patient_id, level=2,
                                  reason=f"Possible {name} - to confirm (patient said: \"{text[:160]}\")",
                                  source=AlertSource.danger_words, dedupe_key=f"danger_check:{m.category}:{ctx.conversation_id}",
                                  conversation_id=ctx.conversation_id,
                                  details={"phrase": m.phrase, "detector": "rules", "judge": "not an emergency"})
                ctx.events.append({"safety": "possible_danger_sign", "category": m.category})
                result.urgent_notes = True
                result.notes.append(
                    f"SAFETY (from system): the patient said '{m.phrase}' ({name}). It may be about someone else, an "
                    "old event or not serious - check first: ask ONE short, direct yes/no question whether they have "
                    f"{name} themselves right now. Do not tell them to call 108 yourself.")
            else:
                await _danger(s, ctx, result, m.category, m.level, text,
                              {"phrase": m.phrase, "category": m.category, "detector": "rules"})
        await s.commit()
    await invalidate_context(ctx.patient_id)
    if result.emergency:
        ctx.emergency = True
    return result


async def apply_judgement(verdict: dict | None, text: str, ctx: ToolContext, context: dict,
                          already: PreCheck | None = None) -> PreCheck:
    """Turn the judge's verdict into actions (code decides the level from the care plan)."""
    result = PreCheck()
    ctx.med_change_asked = bool(verdict and verdict.get("med_change_request"))
    if not verdict:
        return result
    plan = care_plans.plan_of(context)
    done = {e["category"] for e in ctx.events if e.get("safety") == "danger_sign"}   # already raised in this call
    # ...or found by a symptom check (a live call: chest pain found in the check was raised again a turn later, saved
    # with the patient's next words "யாருமே இல்லையே" - nobody is here - and asked about on the next call)
    done |= {f for e in ctx.events if e.get("safety") == "assessment" for f in e["red_flags"]}
    if already and already.emergency:
        return result   # the word list already took over this turn
    async with SessionLocal() as s:
        for sign in verdict.get("signs") or []:
            sid = sign["id"]
            w = judge.SELF_HARM if sid == "self_harm" else plan.sign(sid)
            if w is None or sid in done:
                continue
            if sign.get("negated"):
                if w.level >= 2:
                    result.notes.append(
                        f"SAFETY (from system): the patient talked about {w.say} but may have said they do NOT have it "
                        f"('{sign.get('said', '')[:80]}'). If that is not clear, ask one short yes/no question to confirm.")
                continue
            usual = sid in (context.get("usual_signs") or []) and w.level < care_plans.RED_FLAG_LEVEL
            # saved with the words that named the sign (the judge reads the last lines, not only this one)
            await _danger(s, ctx, result, sid, 1 if usual else w.level, sign.get("said") or text,
                          {"category": sid, "detector": "judge", "said": sign.get("said", "")[:160], "usual": usual})
        if ctx.verified and verdict.get("med_change_request"):
            result.med_change_request = True
            s.add(Ticket(patient_id=ctx.patient_id, conversation_id=ctx.conversation_id, question=text[:500],
                         reason="medication_change_request"))
            ctx.events.append({"safety": "med_change_request"})
            result.notes.append(
                "SAFETY (from system): the patient is asking about stopping/changing/skipping a medicine. A question has "
                "already been sent to their doctor (do NOT call create_doctor_ticket again). Do NOT advise. Tell them to "
                "keep taking it exactly as prescribed until the doctor replies.")
        await s.commit()
    if lang := verdict.get("language_request"):
        result.notes.append(f"NOTE (from system): the patient may be asking to talk in {LANGUAGE_NAME[lang]}. If so, "
                            "speak only that language from your next sentence on.")
    if result.notes:
        await invalidate_context(ctx.patient_id)
    result.urgent_notes = bool(result.notes) and (result.med_change_request or any("do NOT have it" in n for n in result.notes)
                                                  or bool(verdict.get("language_request")))
    if result.emergency:
        ctx.emergency = True
    return result


def merge(a: PreCheck, b: PreCheck) -> PreCheck:
    return PreCheck(notes=a.notes + b.notes, emergency=a.emergency or b.emergency, self_harm=a.self_harm or b.self_harm,
                    med_change_request=a.med_change_request or b.med_change_request,
                    symptom_category=a.symptom_category or b.symptom_category,
                    urgent_notes=a.urgent_notes or b.urgent_notes)


async def before_llm(text: str, ctx: ToolContext, lines: list[tuple[str, str]] | None = None) -> PreCheck:
    """Chat: the judge (waited for - a chat reply can take a moment longer), then the word list with its verdict."""
    async with SessionLocal() as s:
        context = await get_patient_context(s, ctx.patient_id)
    verdict = await judge.check_patient((lines or []) + [("patient", text)], context)
    first = await floor(text, ctx, verdict, judged=verdict is not None, context=context)
    return merge(first, await apply_judgement(verdict, text, ctx, context, first))


async def after_llm(reply: str, ctx: ToolContext, lang: str, pre: PreCheck | None = None) -> tuple[str, bool]:
    """Chat replies. Returns (final reply, was_modified)."""
    modified = False
    if reply.strip():
        async with SessionLocal() as s:
            context = await get_patient_context(s, ctx.patient_id)
        searched = ctx.guide_search_turn == ctx.patient_turn
        verdict = await judge.check_reply(reply, "", context, list(ctx.guide_answers) if searched else None)
        if verdict and verdict["med_advice"]:
            reply, modified = SAFE_MED_REPLY.get(lang, SAFE_MED_REPLY["en"]), True
            ctx.events.append({"safety": "blocked_med_advice"})
        elif verdict and verdict["wrong_medicine_info"] and verdict["fixed_sentence"]:
            reply, modified = verdict["fixed_sentence"], True
            ctx.events.append({"safety": "fixed_medicine_info"})
    if pre and pre.self_harm and settings.mental_health_helpline not in reply:
        reply = SELF_HARM_TEXT.get(lang, SELF_HARM_TEXT["en"]) + " " + reply
        modified = True
    elif ctx.emergency and settings.emergency_number not in reply:
        reply = EMERGENCY_TEXT.get(lang, EMERGENCY_TEXT["en"]) + " " + reply
        modified = True
    return reply, modified
