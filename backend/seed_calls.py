"""A week of FICTIONAL check-in calls for the demo data (seed.py): transcripts in each patient's language, the doctor's
summary, symptoms followed up across days, questions for the doctor, care notes and the alerts they raised - all
consistent with the readings and tablets seed.py writes for the same days."""

from datetime import datetime, timedelta

from app.models import (
    AlertSource,
    AlertStatus,
    CareNote,
    Channel,
    Conversation,
    ConversationStatus,
    Message,
    RiskLevel,
    Role,
    Severity,
    Symptom,
    SymptomStatus,
    Ticket,
    TicketStatus,
)
from app.services.escalation import raise_alert

# ---------- what the bot and the patient say, per language ----------

LINES = {
    "ta": dict(
        hello="வணக்கம் {addr}, நான் டாக்டர் {doc} கிளினிக்ல இருந்து நலம் பேசுறேன். உங்க பிறந்த வருஷம் சொல்லுங்க?",
        thanks="நன்றி {short}.", tablets="இன்னைக்கு காலை மாத்திரை போட்டீங்களா?",
        took="ஆமா, சாப்பிட்டதும் போட்டுட்டேன்.", missed="இல்ல, இன்னைக்கு மறந்துட்டேன்.",
        missed_reply="பரவாயில்ல, இப்போ டாக்டர் சொன்ன மாதிரி அடுத்த வேளைல இருந்து சரியா போடுங்க.",
        sugar="இன்னைக்கு வெறும் வயித்துல சுகர் பார்த்தீங்களா?", sugar_a="{v} இருந்துச்சு.",
        bp="பிபி பார்த்தீங்களா?", bp_a="மேல {s}, கீழ {d}.",
        weight="இன்னைக்கு எடை பார்த்தீங்களா?", weight_a="{v} கிலோ.",
        spo2="ஆக்சிஜன் மீட்டர்ல எவ்வளவு காட்டுச்சு?", spo2_a="{v}.",
        readback="{nums}, சரியா?", yes="ஆமா, சரி.",
        feel="உடம்பு எப்படி இருக்கு?", fine="நல்லா இருக்கேன்.", sorry="அச்சச்சோ, கஷ்டமா இருக்கும்.",
        doubts="வேற ஏதாவது சந்தேகம் இருக்கா?", none="இல்ல, அவ்வளவுதான்.",
        to_doctor="இத டாக்டர் கிட்ட கேட்டு சொல்றேன்.",
        bye="சரிங்க {short}, பத்திரமா இருங்க. நாளைக்கு கூப்பிடுறேன். வணக்கம்.",
    ),
    "hi": dict(
        hello="नमस्ते {addr}, मैं डॉक्टर {doc} के क्लिनिक से नलम बोल रही हूँ। अपना जन्म का साल बताइए?",
        thanks="धन्यवाद {short}।", tablets="आज सुबह की दवा ली?",
        took="हाँ, नाश्ते के बाद ले ली।", missed="नहीं, आज भूल गई।",
        missed_reply="कोई बात नहीं, अगली बार से समय पर लीजिए। मैं डॉक्टर को बता दूँगी।",
        sugar="आज खाली पेट शुगर जाँची?", sugar_a="{v} आई।",
        bp="BP जाँचा?", bp_a="ऊपर {s}, नीचे {d}।",
        weight="आज वज़न देखा?", weight_a="{v} किलो।", spo2="ऑक्सीजन मीटर में कितना आया?", spo2_a="{v}।",
        readback="{nums}, सही है?", yes="हाँ, सही है।",
        feel="आज तबीयत कैसी है?", fine="ठीक हूँ।", sorry="अरे, तकलीफ़ होती होगी।",
        doubts="कोई और सवाल है?", none="नहीं, बस इतना ही।", to_doctor="यह मैं डॉक्टर से पूछकर बताऊँगी।",
        bye="ठीक है {short}, अपना ध्यान रखिए। कल फिर फ़ोन करूँगी। नमस्ते।",
    ),
    "te": dict(
        hello="నమస్కారం {addr}, నేను డాక్టర్ {doc} క్లినిక్ నుండి నలం మాట్లాడుతున్నాను. మీ పుట్టిన సంవత్సరం చెప్పండి?",
        thanks="ధన్యవాదాలు {short}.", tablets="ఈరోజు పొద్దున మాత్ర వేసుకున్నారా?",
        took="అవును, టిఫిన్ తర్వాత వేసుకున్నాను.", missed="లేదు, ఈరోజు మర్చిపోయాను.",
        missed_reply="పర్వాలేదు, తర్వాతి సారి నుండి టైముకి వేసుకోండి. డాక్టర్‌కి చెప్తాను.",
        sugar="ఈరోజు పరగడుపున షుగర్ చూసుకున్నారా?", sugar_a="{v} వచ్చింది.",
        bp="బీపీ చూసుకున్నారా?", bp_a="పైది {s}, కిందది {d}.",
        weight="ఈరోజు బరువు చూసుకున్నారా?", weight_a="{v} కిలోలు.",
        spo2="ఆక్సిజన్ మీటర్‌లో ఎంత వచ్చింది?", spo2_a="{v}.",
        readback="{nums}, కదా?", yes="అవును, కరెక్ట్.",
        feel="ఈరోజు ఆరోగ్యం ఎలా ఉంది?", fine="బాగానే ఉన్నాను.", sorry="అయ్యో, ఇబ్బందిగా ఉంటుంది.",
        doubts="ఇంకా ఏమైనా సందేహాలు ఉన్నాయా?", none="లేదు, అంతే.",
        to_doctor="ఇది డాక్టర్‌ని అడిగి చెప్తాను.",
        bye="సరే {short}, జాగ్రత్తగా ఉండండి. రేపు మళ్ళీ ఫోన్ చేస్తాను. నమస్కారం.",
    ),
    "en": dict(
        hello="Hello {addr}, this is Nalam calling from {doc}'s clinic. Could you tell me your year of birth?",
        thanks="Thank you, {short}.", tablets="Did you take your morning tablets today?",
        took="Yes, after breakfast.", missed="No, I didn't take them today.",
        missed_reply="That's okay. Please take the next dose on time; I'll let the doctor know.",
        sugar="Did you check your fasting sugar today?", sugar_a="It was {v}.",
        bp="Did you check your BP?", bp_a="{s} over {d}.",
        weight="Did you check your weight today?", weight_a="{v} kilos.",
        spo2="What did the oxygen meter show?", spo2_a="{v}.",
        readback="{nums}, is that right?", yes="Yes, that's right.",
        feel="How are you feeling today?", fine="I'm fine.", sorry="I'm sorry, that must be uncomfortable.",
        doubts="Do you have any other questions?", none="No, that's all.",
        to_doctor="I'll ask the doctor and get back to you.",
        bye="Alright {short}, take care. I'll call you again tomorrow. Goodbye.",
    ),
}
NATIVE_NAME = {"Lakshmi": "லட்சுமி", "Ramasamy": "ராமசாமி", "Saroja": "சரோஜா", "Abdul": "அப்துல்",
               "Meenakshi": "மீனாட்சி", "Murugan": "முருகன்", "Selvaraj": "செல்வராஜ்", "Kamala": "कमला",
               "Fatima": "फ़ातिमा", "Padmavathi": "పద్మావతి",
               "Meena": {"ta": "மீனா", "hi": "मीना", "te": "మీనా"}, "Arjun": {"ta": "அர்ஜுன்", "hi": "अर्जुन", "te": "అర్జున్"}}


def _address(first: str, gender: str, lang: str) -> tuple[str, str]:
    """(full address, short address) as the bot says it: 'லட்சுமி அம்மா' / 'அம்மா', 'कमला जी', 'Venkatesh Sir'."""
    if lang == "ta":
        word = "ஐயா" if gender == "M" else "அம்மா"
        return f"{NATIVE_NAME.get(first, first)} {word}", word
    if lang == "hi":
        return f"{NATIVE_NAME.get(first, first)} जी", f"{NATIVE_NAME.get(first, first)} जी"
    if lang == "te":
        return f"{NATIVE_NAME.get(first, first)} గారు", f"{NATIVE_NAME.get(first, first)} గారు"
    word = "Sir" if gender == "M" else "Madam"
    return f"{first} {word}", f"{first} {word}"


# ---------- each patient's week (day 6 = six days ago ... day 0 = today) ----------
# feel:   (what they said, in English for the doctor, symptom or None)
# doubt:  (what they asked, in English, the bot's answer or None = sent to the doctor, doctor's reply or None)
# answer: the doctor's care-plan question (id, what they said, in English, worrying?)
# note:   a fact they told us (a care note the next calls use)

STORY: dict[str, dict[int, dict]] = {
    "lakshmi": {
        6: {"note": "Lives alone; son Karthik visits on Sundays"},
        5: {"feel": ("முட்டி கொஞ்சம் வலிக்குது, நேத்து கோயிலுக்கு நிறைய நடந்தேன்.", "mild knee pain after a long walk to "
                     "the temple", dict(description="knee pain after a long walk", severity="mild", status="gone",
                                        level=1, how_bad="mild", resolved_day=4))},
        4: {"feel": ("முட்டி வலி சரியாயிடுச்சு.", "knee pain gone", None)},
        3: {"doubt": ("வாழைப்பழம் சாப்பிடலாமா?", "Can I eat banana?", None,
                      "One small banana a day is fine, but not along with a rice meal.")},
    },
    "ramasamy": {
        5: {"note": "Went to a family wedding this week and ate sweets there"},
        2: {"feel": ("கொஞ்சம் தாகமா இருக்கு, அடிக்கடி தண்ணி குடிக்கிறேன்.", "more thirsty than usual, drinking water "
                     "often", dict(description="more thirsty than usual", category="very_thirsty", severity="mild",
                                   status="open", level=1, how_bad="mild"))},
        1: {"doubt": ("இனிப்பு கொஞ்சம் சாப்பிடலாமா?", "Can I eat a little sweet?",
                      "டாக்டர் இனிப்பு, ஸ்வீட் காபி, ஜூஸ் தவிர்க்கச் சொல்லியிருக்காங்க. ஒரு சின்ன பழம் பரவாயில்ல.", None)},
    },
    "kamala": {
        6: {"note": "Lives with her son Suresh, who checks her BP"},
        2: {"feel": ("सुबह से सिर में हल्का दर्द है।", "mild headache since the morning",
                     dict(description="mild headache since the morning", severity="mild", status="open", level=1,
                          how_bad="mild"))},
        1: {"doubt": ("क्या मैं BP की गोली रात को ले सकती हूँ?", "Can I take my BP tablet at night instead?", None, None)},
    },
    "venkatesh": {
        6: {"note": "Son Anand helps him with his medicines"},
        3: {"feel": ("A bit tired today, nothing else.", "a bit tired", None)},
        2: {"note": "Ran out of Telmisartan; his son is buying a new strip"},
    },
    "saroja": {
        6: {"note": "Daughter Meera lives nearby and visits every day"},
        2: {"feel": ("மதியம் சாப்பிடறதுக்கு முன்னாடி கை நடுங்குச்சு, வியர்த்துச்சு.", "shaky and sweaty before lunch",
                     dict(description="shaky and sweaty before lunch (possible low sugar)", category="low_sugar_signs",
                          severity="moderate", status="better", level=2, how_bad="moderate", alert=True))},
        1: {"doubt": ("காலை மாத்திரையை சாப்பிட்டதுக்கு அப்புறம் போடலாமா?",
                      "Can I take my tablet after breakfast instead of before?", None, None)},
        0: {"feel": ("காலையில கொஞ்சம் சோர்வா இருந்துச்சு, சர்க்கரை தண்ணி குடிச்சேன், இப்போ பரவாயில்ல.",
                     "felt weak this morning, drank sugar water, better now", None)},
    },
    "abdul": {
        3: {"doubt": ("Evening walking pannalaama?", "Can I go for an evening walk?",
                      "தாராளமா. டாக்டர் தினமும் முப்பது நிமிஷம் நடக்கச் சொல்லியிருக்காங்க.", None)},
        4: {"note": "Walks 30 minutes every evening with a friend"},
    },
    "meenakshi": {
        6: {"note": "Husband Ganesan helps her weigh herself every morning"},
        1: {"feel": ("கணுக்கால் கொஞ்சம் வீங்கியிருக்கு.", "ankles a little swollen",
                     dict(description="ankles a little swollen", category="leg_swelling", severity="moderate",
                          status="open", level=2, how_bad="moderate", alert=True)),
            "answer": ("pillows", "நேத்து மூணு தலையணை வச்சுதான் தூங்க முடிஞ்சுது.",
                       "needed 3 pillows last night, more than usual", True)},
        0: {"answer": ("pillows", "இன்னைக்கும் மூணு தலையணை.", "3 pillows again", True)},
    },
    "joseph": {
        5: {"doubt": ("Can I use my blue inhaler before my morning walk?", "Can I use my reliever inhaler before walking?",
                      None, "Yes - two puffs of Salbutamol 15 minutes before the walk if you usually get breathless.")},
        6: {"note": "Quit smoking ten years ago; walks to the market most mornings"},
    },
    "murugan": {
        6: {"note": "Daughter Revathi checks his weight and sugar"},
    },
    "selvaraj": {
        5: {"note": "Wife Kavitha reminds him about the inhaler"},
    },
    "fatima": {
        6: {"note": "Prefers calls after breakfast"},
        0: {"feel": ("ठीक हूँ, बस सुबह की दवा भूल गई।", "fine; forgot this morning's tablet", None)},
    },
}

CARE_QUESTION_TEXT = {"pillows": "How many pillows did you need to sleep last night?"}


def _nums(kind: str, values: dict, lang: str) -> str:
    return f"{values['systolic']}, {values['diastolic']}" if kind == "bp" else str(values["value"])


async def add_week_of_calls(s, *, pat, p: dict, doctor, rx_rows, readings_by_day: dict, missed: set, today_done: bool,
                            at) -> None:
    """One check-in call per day for the last 6 days (and this morning if `today_done`), as the bot would have made it.
    readings_by_day: day -> [(Reading row, kind, values)] measured before that day's call."""
    lang = p["language"].value
    L = LINES[lang]
    first = p["name"].split()[0]
    addr, short = _address(first, p["gender"], lang)
    doc_first = doctor.name.replace("Dr. ", "").split()[0]
    doc = NATIVE_NAME.get(doc_first, doc_first)
    doc = doc.get(lang, doc_first) if isinstance(doc, dict) else (doc if lang != "en" else doctor.name)
    story = STORY.get(p["key"], {})
    open_symptoms: list[Symptom] = []
    days = range(6, -1 if today_done else 0, -1)
    for day in days:
        start = at(day, p["window"][0].hour, p["window"][0].minute + (7 * day) % 25)
        conv = Conversation(patient_id=pat.id, channel=Channel.voice_outbound, status=ConversationStatus.completed,
                            language=lang, identity_verified=True, started_at=start)
        s.add(conv)
        await s.flush()
        lines: list[tuple[Role, str]] = []
        bot = lambda t: lines.append((Role.agent, t))   # noqa: E731
        said = lambda t: lines.append((Role.patient, t))   # noqa: E731
        ev = story.get(day, {})
        summary, symptoms_en, questions_en, readings_en, concerns = [], [], [], [], []

        bot(L["hello"].format(addr=addr, doc=doc))
        said(str(p["yob"]))
        bot(L["thanks"].format(short=short))
        for sym in open_symptoms:   # follow up what they told us before, like a nurse
            if sym.status == SymptomStatus.open:
                bot({"ta": f"போன தடவை {sym.description} பத்தி சொன்னீங்க. இப்போ எப்படி இருக்கு?",
                     "hi": f"पिछली बार आपने {sym.description} के बारे में बताया था। अब कैसा है?",
                     "en": f"Last time you mentioned {sym.description}. How is it now?"}[lang])
                said({"ta": "கொஞ்சம் பரவாயில்ல.", "hi": "थोड़ा बेहतर है।", "en": "A little better."}[lang])
                sym.status, sym.last_checked_at = SymptomStatus.better, start
                summary.append(f"Earlier complaint ({sym.description}) a little better.")
        took = day not in missed
        bot(L["tablets"])
        said(L["took"] if took else L["missed"])
        if not took:
            bot(L["missed_reply"])
        drugs = ", ".join(rx.drug for rx in rx_rows if "morning" in rx.slots)
        summary.append(f"Took morning tablets ({drugs})." if took else f"Missed this morning's tablets ({drugs}).")
        for reading, kind, values in readings_by_day.get(day, []):
            reading.conversation_id = conv.id
            bot(L[kind])
            answer = L[f"{kind}_a"].format(v=values.get("value"), s=values.get("systolic"), d=values.get("diastolic"))
            said(answer)
            bot(L["readback"].format(nums=_nums(kind, values, lang)))
            said(L["yes"])
            text = {"sugar": f"fasting sugar {values.get('value')} mg/dL", "weight": f"weight {values.get('value')} kg",
                    "spo2": f"oxygen {values.get('value')}%",
                    "bp": f"BP {values.get('systolic')}/{values.get('diastolic')}"}[kind]
            status = str(getattr(reading.status, "value", reading.status)).replace("_", " ")
            readings_en.append(text + ("" if reading.level == 0 else f" ({status})"))
            if reading.level >= 2:
                concerns.append(f"{text} - {status}")
        if readings_en:
            summary.append("Readings: " + "; ".join(readings_en) + ".")
        if ans := ev.get("answer"):
            q_id, their_words, english, worrying = ans
            bot({"ta": "நேத்து ராத்திரி தூங்க எத்தனை தலையணை வேண்டியிருந்துச்சு?",
                 "hi": "कल रात सोने के लिए कितने तकिए लगे?", "en": "How many pillows did you need last night?"}[lang])
            said(their_words)
            conv.care_answers = [{"id": q_id, "ask": CARE_QUESTION_TEXT[q_id], "answer": english, "concern": worrying}]
            summary.append(f"Pillows: {english}.")
            if worrying:
                concerns.append(f"Needed more pillows than usual ({english}) - possible breathlessness lying flat")
                await _alert(s, pat, conv, start, 2, f"Care-plan question: {english} (possible breathlessness lying "
                             "flat)", AlertSource.agent, f"care_answer:{q_id}:{conv.id}", day)
        bot(L["feel"])
        if feel := ev.get("feel"):
            their_words, english, sym = feel
            said(their_words)
            if sym:
                bot(L["sorry"])
                row = Symptom(patient_id=pat.id, conversation_id=conv.id, description=sym["description"],
                              category=sym.get("category"), severity=Severity(sym["severity"]), reported_at=start,
                              status=SymptomStatus(sym["status"]), last_checked_at=start,
                              assessment={"category": sym.get("category") or "other", "level": sym["level"],
                                          "answers": {"how_bad": sym["how_bad"], "happening_now": True,
                                                      "trend": "new", "red_flags_present": []},
                                          "reason": f"{sym['how_bad']} symptom, no warning signs",
                                          "sbar": _sbar(p, sym, readings_en)})
                if sym["status"] == "gone":
                    row.resolved_at = at(sym.get("resolved_day", day), 10, 0)
                s.add(row)
                await s.flush()
                open_symptoms.append(row)
                symptoms_en.append(english)
                if sym.get("alert"):
                    concerns.append(english)
                    await _alert(s, pat, conv, start, sym["level"], f"Symptom check - {sym['description']}: level "
                                 f"{sym['level']} ({sym['how_bad']}, no warning signs)", AlertSource.agent,
                                 f"assessment:{sym.get('category')}:{conv.id}", day)
            elif "gone" in english or "better" in english:
                for row in open_symptoms:
                    row.status, row.resolved_at = SymptomStatus.gone, start
                summary.append(f"Said: {english}.")
            else:
                summary.append(f"Said: {english}.")
        else:
            said(L["fine"])
        bot(L["doubts"])
        if doubt := ev.get("doubt"):
            their_words, english, answer, doctor_reply = doubt
            said(their_words)
            questions_en.append(english)
            if answer:
                bot(answer)
            else:
                bot(L["to_doctor"])
                s.add(Ticket(patient_id=pat.id, conversation_id=conv.id, question=english,
                             status=TicketStatus.answered if doctor_reply else TicketStatus.open,
                             doctor_reply=doctor_reply, answered_by=doctor.id if doctor_reply else None,
                             answered_at=at(max(day - 1, 0), 18, 30) if doctor_reply else None,
                             reply_told_at=at(max(day - 2, 0), 9, 40) if doctor_reply and p["key"] == "joseph" else None,
                             created_at=start))
                summary.append(f"Asked: \"{english}\" - sent to the doctor.")
        else:
            said(L["none"])
        if note := ev.get("note"):
            s.add(CareNote(patient_id=pat.id, conversation_id=conv.id, note=note, source="call", created_at=start))
        bot(L["bye"].format(short=short))

        for i, (role, text) in enumerate(lines):
            s.add(Message(conversation_id=conv.id, role=role, text=text, language=lang,
                          created_at=start + timedelta(seconds=9 * i)))
        conv.ended_at = start + timedelta(seconds=9 * len(lines) + 20)
        conv.summary = " ".join(summary) or "Routine check-in; nothing new."
        conv.risk_level = RiskLevel.high if any("level 3" in c for c in concerns) else \
            RiskLevel.medium if concerns or not took else RiskLevel.low
        conv.extracted = {"summary": conv.summary, "readings_reported": readings_en,
                          "adherence": "taking all" if took else "missed this morning",
                          "symptoms": symptoms_en, "patient_questions": questions_en, "concerns": concerns,
                          "risk_level": conv.risk_level.value, "care_notes": [ev["note"]] if ev.get("note") else []}


def _sbar(p: dict, sym: dict, readings_en: list[str]) -> str:
    return (f"S: {p['name']} reports {sym['description']}. Now: yes; trend: new.\n"
            f"B: {', '.join(p['conditions'])}. Readings today: {'; '.join(readings_en) or 'none'}.\n"
            f"A: severity {sym['how_bad']}; red flags: none.\n"
            f"R: level {sym['level']} ({sym['how_bad']} symptom, no warning signs).")


async def _alert(s, pat, conv, when: datetime, level: int, reason: str, source, key: str, day: int):
    """An alert from a past call: older ones were already seen by the doctor, recent ones are still open."""
    a = await raise_alert(s, patient_id=pat.id, level=level, reason=reason, source=source, dedupe_key=key,
                          conversation_id=conv.id)
    if a is not None:
        a.created_at = when
        if day >= 2:
            a.status, a.acknowledged_at = AlertStatus.resolved, when + timedelta(hours=3)
