"""Demo data. ALL PEOPLE AND PHONE NUMBERS ARE FICTIONAL.

Two doctors, twelve patients with two weeks of readings and tablets, and a week of check-in calls (seed_calls.py:
transcripts in their language, summaries, symptoms followed up, questions for the doctor, alerts). Lakshmi and
Ramasamy (Tamil), Kamala (Hindi), Venkatesh (English) and Padmavathi (Telugu) have NOT been called today: they are
the live-demo patients. Family members log in to the family page with
their phone and the same demo password as the doctors.

Each patient is set up to demo something:
  Lakshmi    - stable diabetes + BP, has a doctor reply waiting to be relayed
  Ramasamy   - fasting sugar rising 3 days in a row  -> anomaly alerts; the live call asks about his thirst
  Kamala     - BP high under Dr. Arjun's stricter limits -> level 2 alerts (Hindi speaker)
  Venkatesh  - missed tablets 3 days running -> adherence alert (English speaker)
  Saroja     - on Glimepiride, sugars drifting low -> hypoglycaemia watch
  Abdul      - BP well controlled, good adherence (Tanglish speaker)
  Meenakshi  - heart failure: weight up 2.4 kg in 3 days -> fluid alert (care plan from the heart-failure template)
  Joseph     - COPD: oxygen and inhaler, doctor's own care plan (saved version) with a personal oxygen limit (his usual is 92-94)
  Padmavathi - stable diabetes + BP, live demo in Telugu

Run:  uv run python seed.py --reset     (drops ALL tables first: every call, alert and reading is deleted - the clean
                                          demo state; tests use their own database, so they never touch it)
      uv run python seed.py             (keeps existing data; adds only doctors / patients that are missing)
"""

import argparse
import asyncio
import random
from datetime import date, datetime, time, timedelta, timezone

from sqlalchemy import select

from app import care_plans
from app.api.auth import hash_password
from app.config import settings
from app.db import Base, SessionLocal, create_tables, engine
from app.agent.tools import DOSE_DUE_HOUR
from app.models import (
    AlertSource,
    CareNote,
    CarePlan,
    CareTeam,
    Doctor,
    DoctorRules,
    DoseSlot,
    FamilyContact,
    FoodRelation,
    Language,
    MedicationLog,
    Patient,
    Prescription,
    Reading,
    Source,
)
from app.safety.thresholds import assess
from app.services.context import invalidate_context
from app.services.escalation import raise_alert
from app.services.monitoring import run_anomaly_checks
from seed_calls import add_week_of_calls

IST = timezone(timedelta(hours=5, minutes=30))
random.seed(42)
# Dashboard login for the fictional demo doctors (phone + this password). Set DEMO_DOCTOR_PASSWORD in .env.
DEMO_PASSWORD = settings.demo_doctor_password

HYPO_FIRST_AID = (
    "If sugar is below 70 or the patient feels shaky/sweaty: take 3 teaspoons of sugar in a glass of water "
    "or 3 glucose tablets, sit down, and check sugar again after 15 minutes. If still low or drowsy, call 108."
)

DOCTORS = [
    {
        "name": "Dr. Meena Raghavan",
        "phone": "+919000010001",
        "specialty": "Diabetologist",
        "rules": {
            "thresholds": {"sugar": {"value": {"high": 301}}},   # very high from 301 (above 300)
            "instructions": (
                "Take Metformin after food to avoid stomach upset. Walk 30 minutes a day if able, preferably after dinner. "
                "Reduce rice portions; avoid sweets, sweet coffee/tea and fruit juices. One small fruit a day is fine. "
                "Check fasting sugar every morning before tea. " + HYPO_FIRST_AID
            ),
            "phrasing": {"address_as": {"ta": "Amma / Ayya", "hi": "ji", "te": "garu", "en": "Sir / Madam"}, "tone": "warm, slow, respectful"},
        },
    },
    {
        "name": "Dr. Arjun Prakash",
        "phone": "+919000010002",
        "specialty": "General Physician",
        "rules": {
            # Stricter BP limits than the default (SMS from 170/105 instead of 180/110)
            "thresholds": {"bp": {"systolic": {"high": 170}, "diastolic": {"high": 105}}},
            "instructions": (
                "Take BP tablets at the same time every morning, even if BP is normal. Limit salt, pickles and papad. "
                "Avoid getting up suddenly from bed. Check BP sitting down after 5 minutes of rest. " + HYPO_FIRST_AID
            ),
            "phrasing": {"address_as": {"ta": "Amma / Ayya", "hi": "ji", "te": "garu", "en": "Sir / Madam"}, "tone": "calm and clear"},
        },
    },
]

METFORMIN = dict(drug="Metformin", dose="500 mg, 1 tablet", slots=["morning", "night"], food_relation=FoodRelation.after_food,
                 tablet_description="white round tablet", purpose="for sugar")
GLIMEPIRIDE = dict(drug="Glimepiride", dose="1 mg, 1 tablet", slots=["morning"], food_relation=FoodRelation.before_food,
                   tablet_description="small pink oval tablet", purpose="for sugar",
                   instructions="Take 15 minutes before breakfast. Do not skip breakfast after taking it.")
AMLODIPINE = dict(drug="Amlodipine", dose="5 mg, 1 tablet", slots=["morning"], food_relation=FoodRelation.any,
                  tablet_description="small white round tablet", purpose="for BP")
TELMISARTAN = dict(drug="Telmisartan", dose="40 mg, 1 tablet", slots=["morning"], food_relation=FoodRelation.any,
                   tablet_description="white long tablet", purpose="for BP")
FUROSEMIDE = dict(drug="Furosemide", dose="40 mg, 1 tablet", slots=["morning"], food_relation=FoodRelation.after_food,
                  tablet_description="small white round tablet", purpose="water tablet, for swelling and breathing")
BISOPROLOL = dict(drug="Bisoprolol", dose="2.5 mg, 1 tablet", slots=["morning"], food_relation=FoodRelation.any,
                  tablet_description="small yellow heart-shaped tablet", purpose="for the heart")
TIOTROPIUM = dict(drug="Tiotropium inhaler", dose="2 puffs", slots=["morning"], food_relation=FoodRelation.any,
                  tablet_description="grey inhaler", purpose="daily inhaler for breathing")
SALBUTAMOL = dict(drug="Salbutamol inhaler", dose="2 puffs when breathless", slots=[],   # as needed: not a timed dose
                  food_relation=FoodRelation.any, tablet_description="blue inhaler", purpose="reliever inhaler",
                  instructions="Only when breathless. Tell the doctor if needed more than 3 times a day.")
ATORVASTATIN = dict(drug="Atorvastatin", dose="10 mg, 1 tablet", slots=["night"], food_relation=FoodRelation.after_food,
                    tablet_description="small white oval tablet", purpose="for cholesterol")

PATIENTS = [
    dict(key="lakshmi", name="Lakshmi Sundaram", phone="+919000000101", yob=1952, gender="F", language=Language.tamil,
         conditions=["Type 2 diabetes", "Hypertension"], doctor=0, window=(time(8, 30), time(10, 0)),
         family=[("Karthik Sundaram", "son", "+919000000201"), ("Divya Karthik", "daughter-in-law", "+919000000202")],
         meds=[METFORMIN, AMLODIPINE], sugar=(125, 10, 0), bp=(132, 84, 6, 0), missed=set(), demo_live=True),
    dict(key="ramasamy", name="Ramasamy Pillai", phone="+919000000102", yob=1948, gender="M", language=Language.tamil,
         conditions=["Type 2 diabetes"], doctor=0, window=(time(9, 0), time(10, 30)),
         family=[("Priya Ramasamy", "daughter", "+919000000203")],
         meds=[{**METFORMIN, "dose": "1000 mg, 1 tablet"}, ATORVASTATIN], sugar=(140, 8, 0), bp=None, missed=set(),
         rising=[158, 176, 194, 215], demo_live=True),
    dict(key="kamala", name="Kamala Devi", phone="+919000000103", yob=1955, gender="F", language=Language.hindi,
         conditions=["Hypertension"], doctor=1, window=(time(8, 0), time(9, 30)),
         family=[("Suresh Kumar", "son", "+919000000204")],
         meds=[TELMISARTAN, AMLODIPINE], sugar=None, bp=(160, 98, 6, 8), missed=set(), demo_live=True),
    dict(key="venkatesh", name="Venkatesh Iyer", phone="+919000000104", yob=1950, gender="M", language=Language.english,
         conditions=["Type 2 diabetes", "Hypertension"], doctor=0, window=(time(10, 0), time(11, 30)),
         family=[("Anand Venkatesh", "son", "+919000000205")],
         meds=[METFORMIN, TELMISARTAN], sugar=(150, 15, 1), bp=(142, 88, 6, 0), missed={1, 2, 3}, demo_live=True,
         also=(1, "Hypertension", {"Telmisartan"})),   # Dr. Arjun treats his BP too and prescribed Telmisartan
    dict(key="saroja", name="Saroja Natarajan", phone="+919000000105", yob=1946, gender="F", language=Language.tamil,
         conditions=["Type 2 diabetes"], doctor=0, window=(time(8, 30), time(10, 0)),
         family=[("Meera Natarajan", "daughter", "+919000000206"), ("Gopal Natarajan", "son", "+919000000207")],
         meds=[GLIMEPIRIDE, METFORMIN], sugar=(88, 6, -1), bp=None, missed=set(), last_sugar=66),
    dict(key="abdul", name="Abdul Rahman", phone="+919000000106", yob=1957, gender="M", language=Language.tamil,
         conditions=["Hypertension"], doctor=1, window=(time(9, 30), time(11, 0)),
         family=[("Ayesha Rahman", "daughter", "+919000000208")],
         meds=[AMLODIPINE], sugar=None, bp=(128, 82, 5, 0), missed=set()),
    dict(key="meenakshi", name="Meenakshi Ganesan", phone="+919000000107", yob=1953, gender="F", language=Language.tamil,
         conditions=["Heart failure", "Hypertension"], doctor=1, window=(time(9, 0), time(10, 30)),
         family=[("Ganesan Murugan", "husband", "+919000000209")],
         meds=[FUROSEMIDE, BISOPROLOL], sugar=None, bp=(124, 78, 5, 0), missed=set(),
         weight=[61.8, 62.0, 61.9, 62.1, 61.9, 62.0, 62.2, 62.0, 62.1, 61.9, 62.0, 62.9, 63.6, 64.4]),
    dict(key="joseph", name="Joseph Fernandes", phone="+919000000108", yob=1951, gender="M", language=Language.english,
         conditions=["COPD"], doctor=1, window=(time(10, 0), time(11, 30)),
         family=[("Maria Fernandes", "daughter", "+919000000210")],
         meds=[TIOTROPIUM, SALBUTAMOL], sugar=None, bp=None, missed=set(),
         spo2=[93, 94, 93, 92, 94, 93, 93, 94, 92, 93, 93, 92, 93, 92],
         plan_edit={"spo2_low": 91, "talk_style": "Speaks fast and gets breathless - give him time, short questions."}),
    dict(key="murugan", name="Murugan Selvam", phone="+919000000109", yob=1949, gender="M", language=Language.tamil,
         conditions=["Heart failure", "Type 2 diabetes"], doctor=1, window=(time(9, 0), time(10, 30)),
         family=[("Revathi Murugan", "daughter", "+919000000211")],
         meds=[FUROSEMIDE, BISOPROLOL, METFORMIN], sugar=(158, 12, 0), bp=None, missed={1},
         weight=[70.2, 70.0, 70.3, 70.1, 70.2, 70.0, 70.1, 70.3, 70.2, 70.1, 70.0, 70.2, 70.1, 70.2],
         also=(0, "Diabetes", {"Metformin"})),   # Dr. Meena treats his sugar and prescribed Metformin
    dict(key="selvaraj", name="Selvaraj Arumugam", phone="+919000000110", yob=1956, gender="M", language=Language.tamil,
         conditions=["COPD", "Hypertension"], doctor=1, window=(time(10, 0), time(11, 30)),
         family=[("Kavitha Selvaraj", "wife", "+919000000212")],
         meds=[TIOTROPIUM, SALBUTAMOL, AMLODIPINE], sugar=None, bp=(138, 86, 6, 0), missed=set(),
         spo2=[95, 94, 95, 95, 94, 95, 94, 95, 95, 94, 95, 94, 95, 95]),
    dict(key="fatima", name="Fatima Begum", phone="+919000000111", yob=1954, gender="F", language=Language.hindi,
         conditions=["Type 2 diabetes"], doctor=0, window=(time(8, 30), time(10, 0)),
         family=[("Imran Sheikh", "son", "+919000000213")],
         meds=[METFORMIN, ATORVASTATIN], sugar=(132, 9, 0), bp=None, missed={0}),
    dict(key="padmavathi", name="Padmavathi Reddy", phone="+919000000112", yob=1954, gender="F", language=Language.telugu,
         conditions=["Type 2 diabetes", "Hypertension"], doctor=0, window=(time(8, 30), time(10, 0)),
         family=[("Srinivas Reddy", "son", "+919000000214")],
         meds=[METFORMIN, AMLODIPINE], sugar=(138, 10, 0), bp=(136, 86, 6, 0), missed=set(), demo_live=True),
]


def at(day_offset: int, hh: int, mm: int) -> datetime:
    d = datetime.now(IST).date() - timedelta(days=day_offset)
    return datetime.combine(d, time(hh, mm), tzinfo=IST)


async def seed(reset: bool) -> None:
    if reset:
        from sqlalchemy import text
        async with engine.begin() as conn:
            await conn.execute(text("DROP TABLE IF EXISTS vitals"))   # pre-care-plan table of old databases (first:
            await conn.run_sync(Base.metadata.drop_all)              # it points at conversations)
    await create_tables()

    async with SessionLocal() as s:
        doctors = []
        for d in DOCTORS:
            doc = await s.scalar(select(Doctor).where(Doctor.phone == d["phone"]))
            if doc is not None and not doc.password_hash:   # dashboard login for doctors seeded before it existed
                doc.password_hash = hash_password(DEMO_PASSWORD)
            if doc is None:
                doc = Doctor(name=d["name"], phone=d["phone"], specialty=d["specialty"],
                             password_hash=hash_password(DEMO_PASSWORD))
                s.add(doc)
                await s.flush()
                s.add(DoctorRules(doctor_id=doc.id, version=1, is_active=True, **d["rules"]))
            doctors.append(doc)

        today: date = datetime.now(IST).date()
        patients: list[Patient] = []
        added: list[Patient] = []
        for p in PATIENTS:
            doctor = doctors[p["doctor"]]
            existing = await s.scalar(select(Patient).where(Patient.phone == p["phone"]))
            if existing is not None:
                patients.append(existing)
                continue
            pat = Patient(
                doctor_id=doctor.id, name=p["name"], phone=p["phone"], year_of_birth=p["yob"], gender=p["gender"],
                language=p["language"], conditions=p["conditions"], call_window_start=p["window"][0],
                call_window_end=p["window"][1], consent_given_at=at(30, 9, 0),
            )
            s.add(pat)
            await s.flush()
            patients.append(pat)
            added.append(pat)
            for i, (name, rel, phone) in enumerate(p["family"], start=1):
                s.add(FamilyContact(patient_id=pat.id, name=name, relation=rel, phone=phone, priority=i,
                                    password_hash=hash_password(DEMO_PASSWORD)))

            rx_rows = []
            for m in p["meds"]:
                rx = Prescription(patient_id=pat.id, prescribed_by=doctor.id, start_date=today - timedelta(days=60), **m)
                s.add(rx)
                rx_rows.append(rx)
            await s.flush()

            # Versioning demo: Ramasamy's Metformin was increased 2 months ago
            if p["key"] == "ramasamy":
                s.add(Prescription(patient_id=pat.id, prescribed_by=doctor.id, start_date=today - timedelta(days=200),
                                   end_date=today - timedelta(days=61), is_active=False, **{**METFORMIN, "dose": "500 mg, 1 tablet"}))

            rules = DOCTORS[p["doctor"]]["rules"]["thresholds"]
            plan = care_plans.from_conditions(p["conditions"])
            if edit := p.get("plan_edit"):   # the doctor's own version of the template, saved for this patient
                spo2 = plan.reading("spo2")
                spo2.levels["*"]["value"].low = edit["spo2_low"]
                plan.talk_style = edit["talk_style"]
                s.add(CarePlan(patient_id=pat.id, version=1, plan=plan.model_dump(mode="json"), created_by=doctor.id))
            plan = care_plans.resolve(plan.model_dump(mode="json"), p["conditions"], rules)

            now = datetime.now(IST)
            live_today = p.get("demo_live")          # the live demo call records today's readings and tablets
            readings_by_day: dict[int, list] = {}

            async def add(kind: str, values: dict, context: str | None, when: datetime, day: int, pat=pat, plan=plan,
                          readings_by_day=readings_by_day, live_today=live_today):
                if day == 0 and (live_today or when > now):
                    return
                d = plan.reading(kind)
                a = assess(d, values, context)
                r = Reading(patient_id=pat.id, kind=kind, values=values, unit=d.unit, context=context, status=a.status,
                            level=a.level, source=Source.voice, measured_at=when)
                s.add(r)
                await s.flush()
                readings_by_day.setdefault(day, []).append((r, kind, values))
                if a.level >= 2 and day <= 2:
                    alert = await raise_alert(s, patient_id=pat.id, level=a.level, reason=a.reason,
                                              source=AlertSource.threshold, dedupe_key=f"reading:{r.id}",
                                              details={"reading_id": str(r.id)})
                    if alert is not None:
                        alert.created_at = when

            # 14 days of readings (day 13 .. day 0 = today)
            for day in range(13, -1, -1):
                if p["sugar"]:
                    mean, sd, drift = p["sugar"]
                    value = round(random.gauss(mean + drift * (13 - day), sd))
                    if p.get("rising") and day < 4:
                        value = p["rising"][3 - day]
                    if p.get("last_sugar") and day == 0:
                        value = p["last_sugar"]
                    await add("sugar", {"value": value}, "fasting", at(day, 7, 15), day)
                if p["bp"] and day % 2 == 0:
                    ms, md, sd, drift = p["bp"]
                    sys_v = round(random.gauss(ms + drift * (13 - day) / 13, sd))
                    dia_v = round(random.gauss(md + drift * (13 - day) / 26, sd / 2))
                    await add("bp", {"systolic": sys_v, "diastolic": dia_v}, None, at(day, 7, 30), day)
                if p.get("weight"):
                    await add("weight", {"value": p["weight"][13 - day]}, None, at(day, 7, 0), day)
                if p.get("spo2"):
                    await add("spo2", {"value": p["spo2"][13 - day]}, None, at(day, 8, 0), day)

                # Adherence for the last 7 days
                if day < 7:
                    for rx in rx_rows:
                        for slot in rx.slots:
                            if day == 0 and (live_today or now.hour < DOSE_DUE_HOUR[slot]):
                                continue  # not due yet today, or the live demo call asks about it
                            s.add(MedicationLog(patient_id=pat.id, prescription_id=rx.id, log_date=today - timedelta(days=day),
                                                slot=DoseSlot(slot), taken=day not in p["missed"]))

            today_done = not live_today and now >= datetime.combine(now.date(), p["window"][0], tzinfo=IST) \
                + timedelta(minutes=30)
            await add_week_of_calls(s, pat=pat, p=p, doctor=doctor, rx_rows=rx_rows, readings_by_day=readings_by_day,
                                    missed=p["missed"], today_done=today_done, at=at)
            if p["key"] == "meenakshi":   # the doctor's own instruction for this patient (it comes before the guide)
                s.add(CareNote(patient_id=pat.id, note="Limit fluids to 1.5 litres a day; weigh every morning before "
                               "breakfast", source="doctor"))

        # Patients seeing a second doctor (also for databases seeded before the care team existed)
        for p, pat in zip(PATIENTS, patients):
            if not p.get("also"):
                continue
            other, treats, drugs = doctors[p["also"][0]], p["also"][1], p["also"][2]
            if not await s.scalar(select(CareTeam).where(CareTeam.patient_id == pat.id, CareTeam.doctor_id == other.id)):
                s.add(CareTeam(patient_id=pat.id, doctor_id=other.id, treats=treats))
                for rx in (await s.scalars(select(Prescription).where(Prescription.patient_id == pat.id,
                                                                      Prescription.drug.in_(drugs)))).all():
                    rx.prescribed_by = other.id
        await s.flush()

        for pat in added:
            await run_anomaly_checks(s, pat.id)
        for pat in patients:
            await invalidate_context(pat.id)
        await s.commit()

    print(f"Added {len(added)} of {len(PATIENTS)} patients (all fictional); the others already existed.")
    for p in PATIENTS:
        print(f"  {p['name']:<18} phone {p['phone']}  year of birth {p['yob']}  ({p['language'].value})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--reset", action="store_true", help="drop and recreate all tables first")
    asyncio.run(seed(parser.parse_args().reset))
