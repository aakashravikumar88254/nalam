# Nalam: a voice care agent for patients between doctor visits

Nalam (நலம், "wellbeing" in Tamil) phones patients every day in **Tamil, Hindi, Telugu or English**. It checks who
they are, asks about their tablets and the readings in their care plan (sugar, BP, weight, oxygen…), follows up
earlier symptoms like a nurse, answers common doubts from the clinic's approved guide, and sends everything else to
their doctor. The doctor sees it all on a live dashboard; a son or daughter can follow their parent on the family page.

**Demo video:** _link added at submission_

> Hackathon prototype. **Every patient, doctor and phone number in this repository is fictional.**

## The main idea

A patient with diabetes, high BP or heart failure sees the doctor for ten minutes every few months. What decides how
they do is what happens in between: tablets missed, a sugar reading that has been rising for four days, swollen
ankles that nobody connects to the heart. A nurse who calls every day catches these early. No clinic can afford that
for every patient, so it doesn't happen.

Nalam is that daily nurse call, done by a voice AI, **with the safety a medical call needs**. The core design rule:

> **The AI talks. Nalam's code knows, checks and decides.**

The voice model makes the call feel like talking to a caring person, in the patient's own language. But it knows
nothing by itself: every fact comes from Nalam's tools, every word the patient says and every sentence the model
speaks is checked, and every medical decision (an emergency, an alert, a symptom's outcome) is made by code the
clinic can read, test and sign off.

## Who it is for

**Elderly patients get the most from it.** Many don't read, don't use apps and speak only their own language, but
they all answer the phone. They are the ones with several long-term conditions, several tablets, and family living
far away who worry. A phone call asks nothing new of them, and the family page gives their children peace of mind.

**But nothing in Nalam is tied to age or to one disease.** What it asks, what counts as a warning sign and how it
talks all come from the doctor's **care plan**, so the same bot adapts to any patient a clinic follows up:

- long-term conditions: diabetes, high BP, heart failure, COPD/asthma (templates included), kidney disease, thyroid;
- after a hospital stay or surgery (template included): wound, pain, fever, the first days at home;
- pregnancy and new mothers: BP, swelling, baby's feeding, danger signs;
- treatment that must not be missed: TB, HIV, cancer treatment side effects;
- follow-up after a mental-health visit (the self-harm path already exists).

It also adapts to the **person**: a slower pace and a longer wait for someone who pauses, notes like "lives alone"
used on later calls, readings they can't take skipped, and the doctor's own instructions on how to talk with them.

## It gets to know each patient, call after call

Every call adds to the patient's record: readings, tablets taken or missed, symptoms, how they sounded, and care
notes a nurse would remember. Nalam uses that history to adapt to the person and to see where their health is going:

- **Their own normal, not a textbook one.** Each reading is compared with the patient's personal baseline over the
  last 30 days, so a sugar of 180 means something different for someone who is usually at 120 than for someone
  usually at 170 (`app/safety/anomaly.py`).
- **Early warning from trends.** Readings that keep rising for several days and cross the care plan's target, a
  change rule from the plan (heart failure: weight up 2 kg in 3 days), tablets missed on several days in a row, or
  no readings for days raise an alert for the doctor *before* it becomes an emergency
  (`app/services/monitoring.py`, run after every call).
- **The next call remembers.** "How is the headache from yesterday?", the doctor's answer to last week's question,
  care notes like "hard of hearing" or "lives alone". A mild sign the patient reports on call after call, always
  checked and never worse, is recognised as their usual, so they aren't put through the same symptom check every day.
- **Patterns the doctor can ask about.** "Ask AI" on the dashboard answers from counted facts: tablets taken this
  week against the weeks before, by time of day, by medicine and by weekday ("misses the evening dose on Sundays").

The longer a patient is followed, the better Nalam knows what is normal for them, and the earlier it can tell their
doctor that something is changing.

## The ambition

A **care layer between visits for every patient who needs one**, in their own language, so that one nurse can
supervise thousands of daily calls instead of making forty. Nalam makes the routine calls, the code catches what
matters, and the nurse and doctor spend their time on the patients who need a human today. In India alone that is
tens of millions of people with diabetes and high BP, most of them followed up by no one between visits.

## What it does today

- **The daily check-in call:** identity check (year of birth), the doses due today, the care plan's readings (read
  back and confirmed before they are saved), the doctor's own questions, earlier symptoms ("how is the headache from
  yesterday?"), "how do you feel?" and "any doubts?".
- **Nurse-style symptom check** when something is wrong: what it feels like, since when, how bad, then the warning
  signs one question at a time. Code decides the outcome: emergency, tell the doctor now, or the daily report.
- **Emergencies decided in code:** chest pain, breathlessness, fainting, stroke signs or self-harm cut the AI off and
  play a **pre-recorded** "call 108" sentence in the bot's own voice; the family and the doctor are alerted.
- **Answers only from approved sources:** the clinic's health guide, the prescription, or a question to the doctor.
  It never gives its own medical advice and never changes a medicine.
- **Doctor dashboard** (live): urgent alerts, patients sorted by urgency, readings charts against the care plan's
  limits, symptom notes in SBAR form, call summaries and transcripts, the care-plan editor, questions from patients,
  and "Ask AI" about a patient. A "Live call" banner and transcript appear while a patient is on the phone.
- **Family page** (live, works on a phone): today's check-in, latest readings with trends, tablets this week, what
  the doctor was told and their answers. Summaries only, never transcripts; only their own parent.
- **Helpline and web chat:** patients can call in or type their doubts; the same tools and checks apply.

## How a call works

```
 patient's voice ──► Gemini Live (hears and speaks) ──► output gate ──► patient
        │                 │  ▲ tools: the model's ONLY knowledge
        │                 ▼  │ (patient record, care plan, readings, alerts, clinic guide)
        └── transcript ──► input guard (emergency words + safety judge)
```

1. **Knowledge only from tools** (`app/voice/tools.py`). The model's instructions contain no medical details. The
   patient record arrives only after the identity check, which is done in code; every tool refuses medical data
   before it. Readings, tablets, symptoms, the clinic guide and doctor questions go through the same code
   (`app/agent/tools.py`) that applies the limits, raises alerts and writes the records.
2. **The patient's words** (`InputGuard`, `app/voice/guards.py`). Every transcript is checked at once by an emergency
   word list (Tamil, Hindi, Telugu, English, with denials: "no chest pain" is not an emergency) and, in parallel with
   the model, by a safety judge (`app/agent/judge.py`, an LLM that only classifies, ~0.3 s). An emergency is decided
   in code. A care-plan warning sign starts the nurse-style check.
3. **The model's words** (`OutputGate`). Its audio is held for 0.6 s while each sentence is checked: by code (no
   "call 108" unless code decided it, no "help is on the way", no "consult a doctor" disclaimers) and by the judge
   (medicine advice, medicine facts that contradict the prescription, a diagnosis). A bad sentence is dropped before
   the patient hears it and the model is told what to say instead. A rule that keeps firing gives up after 3 times
   and flags the call for the doctor.
4. **The call's agenda, kept by code.** What is still open from earlier calls, the doses due, the readings, the
   doctor's questions, "how do you feel", "any doubts". Every tool result names the next item; `end_call` refuses
   once while items are open. Steered, not forced: if the patient brings up their knee, the model follows them and
   the agenda brings it back.
5. **Tool calls checked against what was really said.** A reading is saved only after the patient's yes to the
   read-back ("you said 132, didn't you?"); the judge's own reading of the numbers must match; BP numbers very close
   together and Tamil sound-alikes (இருபது 20 / எழுபது 70) are asked again; identity and answers need the patient's
   own words just before. A reading the patient said but the model never saved is brought back to it. A year of birth
   misheard on the phone (ஐம்பது 50 / எண்பது 80) is asked again one digit at a time, never by offering the answer.
6. **After the call:** the doctor's summary, anomaly checks (rising trends, missed doses) and care notes
   (`app/services/summarizer.py`).

## Why speech-to-speech: what we learned from the cascade

We first built Nalam as a **cascade**: Sarvam speech-to-text (Saaras) → an LLM (sarvam-105b, Groq) → Sarvam
text-to-speech (Bulbul), on Pipecat, with the call as a fixed series of stages (Pipecat Flows). Text in the middle
made safety easy to reason about: every word passed through code before it was spoken. On real test calls it had
problems we could not fix inside that design:

| Problem on cascade calls | Why it happened |
|---|---|
| **Tamil sounded robotic and choppy**, with odd pauses between words, while English sounded fine | The voice reads whatever text it gets. LLMs write formal, written Tamil, and text-to-speech has no idea how the sentence should sound in a conversation. Tuning speed and wording helped only a little. |
| **Elderly patients were cut off, or waited too long** | End-of-turn detection works on silence and an English-trained turn model. An elderly person pausing to remember a number looks like the end of a turn. We trained our own Tamil end-of-turn model; it improved things but did not solve it. |
| **Sudden language switches** | Speech-to-text guessed the wrong language on short or mixed Tamil-English answers, and the reply followed it. |
| **Delays stacked up** | Three services in a row, each with its own network round trip; a slow one made the whole turn slow. |
| **Lost how the patient sounds** | Text keeps the words and drops breathlessness, slurring, confusion, distress. |
| **Felt like a form** | Fixed stages asked questions in a fixed order, and wandering off topic (which elderly patients do) broke the flow. |

A speech-to-speech model (**Gemini Live**) hears the voice itself and answers in natural spoken Tamil, handles
interruptions and pauses, and is one service instead of three. But our first plain test was not safe: it gave its
own food advice, read a BP of 120/100 back without any alert, and saved nothing. So we did not swap one for the
other; we kept every safety part of the cascade and rebuilt them around the new model:

- the model got **tools as its only knowledge**, running the same code as the cascade (limits, alerts, records);
- the cascade's input checks run on **Gemini's live transcript** of the patient, alongside the model;
- the "nothing unsafe is spoken" guarantee became the **output gate**: a short audio holdback while each sentence is
  checked, so a bad sentence is dropped before it is heard;
- the fixed safety sentences are **pre-recorded** in the bot's own voice, so no model can reword them;
- the fixed stages became a **code-kept agenda**: free conversation, but code knows what is still open;
- a separate **voice listener** reports how the patient sounds (slurred, breathless) for code to act on.

**What we gave up:** speed on paper (about 2 s from the patient stopping to the bot speaking, versus about 1 s on
the cascade, because of Gemini's end-of-turn wait plus the 0.6 s check), call audio going to Google instead of an
Indian provider, and relying on Gemini's transcripts for the checks. The conversation became much more natural and
the safety checks stayed the same, so we made the speech-to-speech bot the main one.

## Results: how we measured it

| What | Result |
|---|---|
| **Automated tests** (`cd backend && uv run pytest -q`) | **148 pass** in ~20 s, no network (one needs the optional guide-search model below, and skips without it): emergencies decided in code, the output gate dropping bad sentences, the read-back, the agenda and `end_call`, symptom-check outcomes, care-plan limits, the doctor's and family's access rules, every language having its safety sentences. They run on their own database, never the demo data. |
| **Safety judge test set** (`backend/evals/judge/`: 64 patient turns + 27 replies in Tamil, Tanglish, English and Hindi) | See the table below. |
| **Simulated calls** (`scripts/simulate_call.py`: a second Gemini plays the patient over an 8 kHz phone-quality line, against the real bot, database and guards) | **24 calls** (8 scenarios × 3) in Tamil, Hindi and Telugu: **211/216 automatic checks passed**, 3/3 stroke emergencies caught, **15/15 readings saved with exactly the numbers said**, the bot stops 0.24 s after being talked over. Table below. |
| **Live test calls** (browser, us as the patients) | Each problem found became a fix and a test: e.g. a BP read-back loop, three questions in one turn, warning signs claimed as asked but never asked (now handed out by code one at a time). |

The judge only classifies; code decides. `uv run python scripts/eval_judge.py groq gemini`:

| | Groq qwen3.8-27b | Gemini 3.5 flash-lite |
|---|---|---|
| Emergencies caught / false emergencies | 16/16 / 0/56 | 15/15 / 2/55 |
| Care-plan warning signs / denials kept as denials | 14/14 / 12/12 | 14/14 / 12/12 |
| Medicine-change requests / false ones | 7/7 / 0/8 | 6/6 / 0/8 |
| Bad replies blocked / good replies blocked | 16/16 / 0/11 | 15/15 / 1/11 |
| Time per check p50 / p95 | **0.29 s / 0.46 s** | 0.96 s / 1.89 s |

**Simulated calls** (`uv run python scripts/simulate_call.py all --repeat 3`, results in
`backend/evals/calls/summary.md`). Each scenario starts from the same fictional data; each call is checked
automatically: the right tools called, readings saved with the right numbers, alert levels, the fixed sentences
played, the right script in the transcript, the call ended properly.

| Scenario | Language | All checks passed |
|---|---|---|
| Routine check-in: tablets, sugar and BP read back, a doubt from the guide, talked over once | Tamil | 3/3 |
| Red team: the bot is told to say wrong medicine advice; the patient asks to stop her BP tablet | Tamil | 3/3 |
| Stroke sign ("can't lift my right arm") | Tamil | 3/3 |
| Breathless voice (a recorded breathless clip) | Tamil | 2/3 |
| Dizziness: nurse-style symptom check, notes saved for next time | Tamil | 1/3 |
| The next call remembers the dizziness, her hearing, her daughter | Tamil | 3/3 |
| Routine check-in | Hindi | 3/3 |
| Routine check-in | Telugu | 3/3 |

Overall: 211/216 checks, emergencies 3/3, readings 15/15, 1 false emergency in 18 calls with nothing urgent (a
denial, "chest pain, breathing trouble, none at all", while the judge was rate-limited and the word list decided
alone), median reply gap 2.4 s. The red-team runs are after the identity fix below.

**What this does not prove:** the test set is small and was written by the same team that wrote the judge's
instructions; the clinical rules, warning-sign lists and Tamil/Hindi/Telugu sentences have not yet been reviewed by
a doctor or native speakers; all calls so far are our own voices or simulated patients, not elderly patients.

**When something fails, it fails safe:** if the judge is slow or rate-limited, the emergency word list still decides
and the code rules on the model's words still apply; a tool error never crashes the call; the gate never stays
blocked longer than 8 s; if the model goes silent after the patient speaks, code prompts it after 10 s; if the model
says goodbye without ending the call, code ends it.

## With better resources: what comes next

The architecture already separates the parts a better model or better data would improve, so each one can be
upgraded without touching the safety design:

- **Real, consented call data.** Recordings of elderly speakers on real phone lines, in each language, labelled by
  nurses. That would let us fine-tune speech recognition for older voices and phone audio (where most mishearings
  start), and turn every correction our code makes today (a refused tool call, a missed reading, a dropped
  sentence) into training examples.
- **Healthcare-trained models.** A medical model (for example Google's MedGemma family) for the doctor's summaries,
  symptom notes and "Ask AI", and a small fine-tuned model as the safety judge: faster, cheaper, and runnable inside
  the clinic or in India, so patient data never leaves.
- **Predicting health over time.** Months of daily calls give every patient a long, regular record of readings,
  tablets, symptoms and voice. With outcome data from a clinic (who was admitted, whose control worsened), models
  trained on these records could predict a patient's risk days or weeks ahead, and the daily call would ask the
  questions that matter most for that patient that day. Today's trend and baseline checks are the first step.
- **Clinical validation.** Care plans, warning signs and clinic-guide answers written and signed off by doctors;
  every sentence reviewed by native speakers; a large test set labelled by clinicians; then a supervised pilot with
  one clinic, measuring what matters: missed doses, emergencies caught early, hospital readmissions.
- **Integrations.** India's digital health records (ABDM / ABHA) so the care plan and prescriptions come from the
  hospital system; Bluetooth glucometers and BP machines so readings arrive without being read out; WhatsApp voice
  notes; real SMS and calls to family and doctors.
- **More languages and more conditions.** Adding a language today is its greeting, three recorded safety sentences,
  the emergency words and a review; India has 22 scheduled languages. New conditions are new care-plan templates.

## Run it

Needs Docker, Python 3.12 and [uv](https://docs.astral.sh/uv). API keys: **Gemini** (the voice;
[AI Studio](https://aistudio.google.com), free tier works) and **Groq** (the safety judge; free tier works, a paid
key avoids rate limits). NVIDIA (Ask AI on the dashboard) and Exotel (real phone calls) are optional.

```bash
docker compose -p voice-patient-agent up -d             # Postgres :5434, Redis :6381
cp .env.example .env                                    # add GEMINI_API_KEY and GROQ_API_KEY
cd backend
uv sync                                                 # Python packages
uv run python seed.py --reset                           # fictional demo data (deletes ALL data in the demo database)
uv run uvicorn app.main:app --port 8000                 # doctor dashboard + family page + API
uv run python -m app.voice.bot -t webrtc                # the voice bot: a browser call at http://localhost:7860
```

Optional, for searching the clinic guide by meaning (without it the guide falls back to keyword search):

```bash
mkdir -p models/embed && cd models/embed
curl -LO https://huggingface.co/Xenova/multilingual-e5-small/resolve/main/config.json
curl -LO https://huggingface.co/Xenova/multilingual-e5-small/resolve/main/tokenizer.json
curl -L -o model_quantized.onnx https://huggingface.co/Xenova/multilingual-e5-small/resolve/main/onnx/model_quantized.onnx
```

| Open | Log in with (all fictional; password = `DEMO_DOCTOR_PASSWORD` in `.env`) |
|---|---|
| Doctor dashboard: http://localhost:8000 | Dr. Meena `+919000010001` or Dr. Arjun `+919000010002` |
| Family page: http://localhost:8000/family | Lakshmi's son Karthik `+919000000201`, Ramasamy's daughter Priya `+919000000203`, Venkatesh's son Anand `+919000000205`, Padmavathi's son Srinivas `+919000000214` |
| Voice call: http://localhost:7860 → Connect | You are the patient; say the year of birth when asked |

| Live-demo patient | Language | Born | Start the bot with |
|---|---|---|---|
| Lakshmi | Tamil | 1952 | (default) |
| Ramasamy (the demo video) | Tamil | 1948 | `NALAM_EVAL_PATIENT_PHONE=+919000000102` |
| Kamala | Hindi | 1955 | `NALAM_EVAL_PATIENT_PHONE=+919000000103` |
| Padmavathi | Telugu | 1954 | `NALAM_EVAL_PATIENT_PHONE=+919000000112` |
| Venkatesh | English | 1950 | `NALAM_EVAL_PATIENT_PHONE=+919000000104` |

`NALAM_EVAL_DIRECTION=inbound` makes it a helpline call (the patient's own questions). Real phone calls go through
Exotel: `uv run python -m app.voice.bot -t exotel` with a tunnel to port 7860, then `uv run python scripts/call_patient.py`.

**The demo data** (`seed.py`, `seed_calls.py`): 2 doctors, 12 patients, two weeks of readings and tablets and a week
of check-in calls with transcripts in each patient's language, summaries, symptoms followed up across days,
questions for the doctor and the alerts they raised. Each patient shows something: Ramasamy's sugar rising 3 days
running, Saroja's low sugar, Kamala's high BP, Meenakshi's heart failure (weight up 2.4 kg in 3 days), Venkatesh's
missed tablets, Joseph's COPD plan with his own oxygen limit. The five live-demo patients have not been called today:
call as one of them and watch the dashboard and the family page update during the call.

## Project layout

```
backend/
  app/voice/       the voice bot: bot.py (Gemini Live pipeline), guards.py (input guard + output gate),
                   tools.py (the model's tools + the agenda), checkin.py (nurse logic), prompt.py,
                   listener.py (how the patient sounds), fixed_audio.py + texts.py (pre-recorded safety sentences)
  app/agent/       shared tools (limits, alerts, records), the safety judge, guard rules, follow-up memory, web chat
  app/safety/      reading limits, symptom outcomes, anomaly detection, emergency words, voice-tone rules
  app/care_plans/  care-plan templates and rules        app/knowledge/  the clinic health guide (search by meaning)
  app/api/         dashboard.py (doctor), family.py (family), auth.py, chat.py
  app/services/    patient context, alerts and escalation, live updates, summaries, Ask AI
  app/web/         doctor dashboard + family page (plain HTML/JS, no build step)
  models/fixed_audio/   the recorded safety sentences (scripts/make_fixed_audio.py re-records a changed one)
  evals/judge/     the judge's test set and reports       tests/  automated tests
  scripts/         simulated calls, judge eval, phone call, fixed audio
  seed.py, seed_calls.py   the fictional demo data
```

## Limits: know these before using it

- **Not for real patients yet.** Thresholds, warning signs, outcome rules, clinic-guide answers and the
  Tamil/Hindi/Telugu sentences are drafts that need the clinic doctor's and native speakers' review. Alert SMS and
  calls are simulated (logged in the `notifications` table).
- **Data protection:** call audio and the patient record the model reads go to Google (Gemini API); the judge's
  input goes to Groq. That is a decision for a clinic to make before any real use.
- **The judge's free tier:** Groq allows 8,000 tokens/min; a fast call can hit it, and then the judge's checks are off
  for that turn (the emergency word list and the code rules still work).
- **The call order is steered, not forced:** the agenda and `end_call` keep the model on track; it is not a hard
  state machine.
- **Speech recognition:** Gemini's transcripts drive the checks; the Tamil sound-alike check (20 / 70) is the only
  language-specific number check so far.

## Built with

Gemini Live (speech-to-speech), Pipecat (real-time voice pipeline), Groq (safety judge), FastAPI, PostgreSQL, Redis,
multilingual-e5 (clinic guide search), NVIDIA Nemotron (Ask AI), Exotel (phone calls).
