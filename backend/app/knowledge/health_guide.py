"""Clinic health guide: approved answers to common patient questions (food, tea/coffee, fasting, exercise...).

RAG in two steps:
  1. Retrieve (retrieve()): the LLM calls search_health_guide with the question in English; we search the guide by
     MEANING with a local multilingual embedding model (knowledge/embedder.py), using both that English question and
     the patient's own words (Tamil script, Tanglish, Hindi...), plus a small keyword bonus. The top 3 entries go back.
     No model -> keyword search (search()), as before. ~2 ms, no API cost, nothing leaves this machine.
  2. Generate: the LLM picks the ONE entry that really answers the question and says only that, short, in the
     patient's language. None fits -> the question becomes a doctor ticket.
Per patient: an entry can have answers for specific conditions (care-plan template keys: diabetes, hypertension,
heart_failure, copd_asthma, after_surgery). CODE picks the answer for this patient - the strictest one that applies
("mutton: a small portion now and then" in general, "avoid" with heart failure or high BP) - the LLM only says it.
Medicine-change questions never reach the guide (code sends them to the doctor).

!!! PLACEHOLDER CONTENT: general guidance written for the demo. Every answer must be reviewed and approved by the
    clinic's doctor before real use (set `approved` per entry). Answers never touch medicine doses or timing. !!!
"""

import math
import re
from dataclasses import dataclass


@dataclass(frozen=True)
class Variant:
    """The answer for patients with one of these conditions (care-plan template keys)."""
    conditions: tuple[str, ...]
    answer: str
    strictness: int = 1    # when several apply, the strictest wins: 1 = limit / take care, 2 = avoid / doctor's limit


@dataclass(frozen=True)
class Entry:
    id: str
    question: str
    keywords: str                      # extra words people use (English, as the LLM translates the question)
    answer: str                        # the general answer (no variant applies)
    conditions: tuple[str, ...] = ()   # only for patients with one of these (care-plan template keys)
    drugs: tuple[str, ...] = ()        # only for patients taking one of these
    ask_doctor_too: bool = False       # general answer + still send the question to the doctor
    approved: bool = False             # set True once the clinic doctor has reviewed it
    variants: tuple[Variant, ...] = () # answers for specific conditions
    steps: tuple[str, ...] = ()        # a how-to: said ONE step at a time on a call (voice/flow.py instructions_node)
    stop_if: str = ""                  # said after the last step: when to stop and get help


HF, BP, DM, LUNG, SURG = "heart_failure", "hypertension", "diabetes", "copd_asthma", "after_surgery"


GUIDE: list[Entry] = [
    Entry("tea_coffee", "Can I drink tea or coffee after my tablet?",
          "tea coffee kaapi chai milk drink cup after before with tablet medicine morning",
          "Take your tablets with plain water. Tea or coffee is fine a little later, without sugar or with a sugar-free "
          "tablet, and not more than two cups a day."),
    Entry("rice", "Can I eat rice?", "rice white rice brown rice meals lunch dinner quantity how much plate biryani",
          "Yes, but a smaller portion. Fill half the plate with vegetables, a quarter with dal or curd, and keep rice to "
          "a quarter. Millets or brown rice are better than white rice.", conditions=("diabetes",)),
    Entry("sweets", "Can I eat sweets?", "sweet sweets dessert payasam laddu mithai cake chocolate festival function wedding",
          "Sweets raise sugar very fast, so it's best to avoid them. On a festival day, take only a very small piece once.",
          conditions=(DM,)),
    Entry("fruits", "Which fruits can I eat?",
          "fruit fruits mango banana grapes apple guava orange papaya jackfruit chikoo sapota watermelon",
          "Guava, apple, orange and papaya are good, one small portion at a time. Mango, banana, grapes, jackfruit and "
          "sapota raise sugar more, so only a few pieces. Eat the whole fruit, not juice.", conditions=(DM,)),
    Entry("juice", "Can I drink fruit juice or soft drinks?", "juice fruit juice soft drink cool drink soda cola bottle",
          "Better to avoid fruit juice and soft drinks; they raise sugar quickly. Eat the whole fruit instead, and drink "
          "water or buttermilk."),
    Entry("coconut_water", "Can I drink tender coconut water?", "tender coconut water elaneer ilaneer",
          "Half a glass now and then is fine for most people. If you have a kidney problem, ask your doctor first.",
          variants=(Variant((HF,), "Count it in your daily limit for drinks. Ask your doctor first, as it is high in "
                                   "potassium.", 2),)),
    Entry("jaggery_honey", "Is jaggery or honey okay instead of sugar?",
          "jaggery vellam gur honey brown sugar palm sugar karupatti instead of sugar natural sweet",
          "Jaggery, honey and palm sugar raise sugar just like white sugar, so avoid them too.", conditions=(DM,)),
    Entry("sweetener", "Can I use sugar-free tablets?", "sugar free sweetener artificial sugarless stevia",
          "A small amount of sugar-free sweetener in tea or coffee is okay.", conditions=(DM,)),
    Entry("salt", "Can I eat pickle, papad or salty food?",
          "salt salty pickle oorugai achaar papad appalam dry fish karuvadu chips namkeen snacks",
          "Please keep salt low. Avoid pickles, papad, dry fish and salty snacks, and don't add extra salt at the table.",
          conditions=(BP, HF), variants=(
              Variant((HF,), "Salt makes the body hold water, which is hard on the heart. Avoid pickles, papad, dry fish, "
                             "salty snacks and ready-made food, and don't add salt at the table.", 2),)),
    Entry("fasting", "Can I fast or skip a meal?",
          "fast fasting vratham upvas skip meal skip breakfast temple festival ekadasi navratri ramzan empty stomach",
          "Please don't skip meals without telling your doctor first. Your doctor will tell you what to do with your "
          "tablets on a fasting day. I'll ask the doctor for you.", ask_doctor_too=True),
    Entry("alcohol", "Can I drink alcohol?", "alcohol drink drinking beer whisky brandy liquor toddy wine",
          "Alcohol is best avoided. It can raise BP and can make sugar drop too low with diabetes tablets.", variants=(
              Variant((HF,), "Please don't drink alcohol at all - it weakens the heart further.", 2),
              Variant((SURG,), "No alcohol while you are healing and taking your tablets.", 2))),
    Entry("smoking", "Can I smoke?", "smoke smoking cigarette beedi tobacco chewing paan",
          "Smoking and tobacco harm the heart and blood vessels. Stopping is one of the best things you can do; your doctor "
          "can help.", variants=(
              Variant((LUNG,), "Stopping smoking is the most important thing for your lungs - even a few cigarettes make "
                               "breathing worse. Your doctor can help you stop.", 2),)),
    Entry("exercise", "Can I go for a walk or exercise?", "walk walking exercise yoga activity morning walk evening",
          "A slow walk of 20 to 30 minutes on most days is very good, best after food. If you feel dizzy, sweaty or "
          "breathless, stop and sit down.", variants=(
              Variant((HF,), "Gentle walking is good, at a pace where you can still talk. No heavy lifting. If you get "
                             "breathless, dizzy or have chest discomfort, stop and rest.", 1),
              Variant((LUNG,), "Walking helps your lungs - go slowly, breathe out through pursed lips, and rest when "
                               "breathless. Keep your reliever inhaler with you.", 1),
              Variant((SURG,), "Short, slow walks several times a day help healing. Don't lift anything heavy until your "
                               "doctor says it's okay.", 2))),
    Entry("home_remedy", "Can I take bitter gourd juice, fenugreek or other home remedies?",
          "home remedy bitter gourd pavakkai karela fenugreek vendhayam methi cinnamon neem nilavembu amla natural cure",
          "As part of food these are fine, but never instead of your tablets. Keep taking your tablets as the doctor said."),
    Entry("herbal_medicine", "Can I take ayurvedic, siddha or homeopathy medicine with my tablets?",
          "ayurveda ayurvedic siddha homeopathy herbal unani country medicine nattu marundhu powder churnam",
          "Please don't start any other medicine without asking your doctor; some can mix badly with your tablets. "
          "I'll ask the doctor for you.", ask_doctor_too=True),
    Entry("grapefruit", "Is grapefruit okay with my BP tablet?", "grapefruit pomelo pampara mas sathukudi citrus",
          "Please avoid grapefruit and pomelo with your BP tablet Amlodipine. Other fruits like orange are fine.",
          drugs=("amlodipine",)),
    Entry("milk_curd", "Can I have milk, curd or buttermilk?", "milk curd thayir dahi buttermilk mor chaas ghee paneer",
          "Milk without sugar, plain curd and buttermilk are good. Keep ghee to a little."),
    Entry("breakfast", "Can I eat idli, dosa or upma?", "idli dosa upma pongal chapati roti poori breakfast tiffin",
          "Two idlis or one or two dosas with sambar and vegetables is a good breakfast. Avoid poori and fried items, and "
          "go easy on coconut chutney."),
    Entry("starchy", "Can I eat potato or tapioca?", "potato urulai aloo tapioca maravalli sweet potato yam",
          "These are starchy and raise sugar, so take only a small portion, not with a full plate of rice.",
          conditions=(DM,)),
    Entry("non_veg", "Can I eat egg, fish or chicken?", "egg eggs fish chicken mutton meat non veg nonveg prawn",
          "Eggs, fish and chicken are fine, cooked as curry, boiled or grilled, not deep fried. A small portion of mutton "
          "now and then is okay.", variants=(
              Variant((HF, BP), "Fish and chicken are better, cooked as curry, boiled or grilled, not fried. Please avoid "
                                "mutton and red meat - they are hard on the heart.", 2),
              Variant((DM,), "Eggs, fish and chicken are fine, not deep fried, with vegetables. Keep mutton and red meat "
                             "low.", 1),
              Variant((SURG,), "Eggs, fish, chicken and dal help the wound heal - have some every day, not fried.", 1))),
    Entry("fried_oil", "Can I eat fried food?", "fried oil bajji bonda vada samosa murukku deep fry snacks",
          "Fried snacks are best kept for rare occasions. Cook with less oil at home.", variants=(
              Variant((HF, BP), "Please avoid fried and salty snacks; they are hard on the heart.", 2),)),
    Entry("water", "How much water should I drink?", "water drink how much litres thirsty",
          "Drink water through the day when thirsty, unless your doctor told you to limit water.", variants=(
              Variant((HF,), "With your heart condition, drink only as much as your doctor said each day - tea, soup and "
                             "buttermilk count too. Weigh yourself every morning.", 2),
              Variant((SURG,), "Drink enough water through the day - it helps healing and prevents constipation.", 1))),
    Entry("check_sugar", "How do I check my sugar with the glucometer?",
          "check sugar fasting glucometer how test when morning reading strip lancet prick finger",
          "Fasting sugar is checked in the morning before you eat or drink anything except water.", steps=(
              "Wash your hands with soap and warm water and dry them well.",
              "Put a new strip into the glucometer.",
              "Prick the side of a fingertip with the lancet - the side hurts less than the middle.",
              "Touch the drop of blood to the end of the strip and wait for the number.",
              "Note the number and whether it was before or after food, and throw the used lancet away safely."),
          stop_if="If the number is below 70, or above 300, or you feel shaky or sweaty, tell your doctor right away."),
    Entry("check_bp", "How do I check my BP correctly?", "check bp machine how measure correctly arm reading cuff",
          "Sit quietly for five minutes first, keep your arm resting at chest level, and don't talk while it measures.",
          steps=(
              "Sit on a chair with your back supported and your feet flat on the floor. Rest for five minutes.",
              "Wrap the cuff on your bare upper arm, about two fingers above the elbow, not too tight.",
              "Rest your arm on a table so the cuff is at the level of your chest.",
              "Press start, and keep still and quiet until it finishes.",
              "Wait one minute, measure once more, and note both readings."),
          stop_if="If the upper number is 180 or more, or you have a bad headache or chest pain, tell your doctor at once."),
    Entry("oxygen_meter", "How do I use the finger oxygen meter?", "oxygen meter oximeter spo2 finger clip saturation",
          "Put it on a warm finger, keep still for a minute and read the steady number.", conditions=(LUNG, HF),
          steps=(
              "Sit and rest for a few minutes, and warm your hand if it is cold.",
              "Remove nail polish from that finger and clip the meter on.",
              "Keep your hand still on your chest for about one minute.",
              "Read the number once it stops changing."),
          stop_if="If it shows below 92, or your lips look blue, or you are very breathless, call your doctor or 108."),
    Entry("thermometer", "How do I check my temperature?", "temperature thermometer fever check how measure",
          "Put the thermometer under your tongue with your mouth closed until it beeps.", steps=(
              "Don't eat or drink anything hot or cold for 15 minutes before.",
              "Put the tip under your tongue and close your mouth.",
              "Wait until it beeps, then read the number."),
          stop_if="If it is 100.4 or more after an operation, or with chills, tell your doctor today."),
    Entry("insulin_pen", "How do I inject insulin with the pen?",
          "insulin injection inject pen needle how where site shot", "Inject into the tummy or thigh, a different spot "
          "each time, with a new needle. How much and when is only as your doctor prescribed.", drugs=("insulin",),
          steps=(
              "Wash your hands. Check it is the right insulin and not past its date.",
              "Put a new needle on the pen and remove both caps.",
              "Turn the dial to 2 units and press it into the air, to check a drop comes out.",
              "Now turn the dial to your dose, exactly as your doctor prescribed.",
              "Pinch a little skin on your tummy, two fingers away from the belly button, or on the front of your thigh.",
              "Push the needle straight in, press the button fully and count slowly to ten before taking it out.",
              "Use a different spot next time, and throw the needle away safely."),
          stop_if="If you feel shaky, sweaty or confused afterwards, check your sugar and take sugar water if it is "
                  "below 70, and tell your doctor."),
    Entry("insulin_store", "How do I store insulin?", "insulin store storage fridge keep travel",
          "Keep unopened insulin in the fridge door, never in the freezer. The pen you are using can stay at room "
          "temperature, away from the sun, for about a month.", drugs=("insulin",)),
    Entry("wound_dressing", "How do I clean the wound or change the dressing?",
          "wound clean dressing change bandage stitches cut cleaning", "Only change the dressing if your doctor or "
          "nurse said to; wash your hands first and keep it clean and dry.", conditions=(SURG, DM),
          steps=(
              "Only do this if your doctor or nurse said you can change it yourself. Wash your hands well with soap.",
              "Gently take off the old dressing. If it sticks, wet it a little with clean boiled-and-cooled water.",
              "Look at the wound: note any redness, swelling, pus or bad smell.",
              "Clean around the wound gently with clean gauze and boiled-and-cooled water, from the wound outwards.",
              "Pat it dry with clean gauze and put on a new clean dressing without touching the side that touches the "
              "wound.",
              "Wash your hands again."),
          stop_if="If the wound is red, hot, swollen, has pus or a bad smell, opens up, or you get a fever, tell your "
                  "doctor today."),
    Entry("foot_care", "How should I take care of my feet?", "foot feet care cut wound slipper chappal barefoot",
          "Look at your feet every day for cuts, and always wear slippers, even at home. Tell your doctor about any wound.",
          conditions=(DM,)),
    # heart failure
    Entry("weigh_daily", "Why should I weigh myself every day?", "weigh weight scale daily every day why morning",
          "Weigh yourself every morning after the toilet, before breakfast. Gaining 2 kg in 2-3 days can mean water is "
          "building up - tell your doctor.", conditions=(HF,)),
    Entry("sleep_breathless", "Why do I need more pillows at night?", "pillow pillows sleep night lying flat breathless",
          "Needing more pillows or waking up breathless can mean water is building up. Tell your doctor, and if you "
          "are breathless at rest, call 108.", conditions=(HF,)),
    # COPD / asthma
    Entry("inhaler_use", "How do I use my inhaler?", "inhaler puff pump spacer use how technique",
          "Breathe out fully, seal your lips on the inhaler, press once while breathing in slowly and deeply, then hold "
          "your breath for about 10 seconds. Rinse your mouth after the steroid inhaler.", conditions=(LUNG,),
          steps=(
              "Take the cap off and shake the inhaler well.",
              "Breathe out fully, away from the inhaler.",
              "Put it in your mouth and close your lips around it.",
              "Press it once as you start to breathe in slowly and deeply.",
              "Hold your breath and count to ten, then breathe out slowly.",
              "If you need a second puff, wait one minute. After the steroid inhaler, rinse your mouth with water."),
          stop_if="If your reliever inhaler doesn't help, or you need it more than 3 times a day, tell your doctor; if "
                  "you are too breathless to talk, call 108."),
    Entry("smoke_dust", "What should I avoid for my breathing?", "dust smoke firewood mosquito coil incense agarbathi cold air",
          "Avoid smoke from firewood, mosquito coils, incense and cigarettes, and dust. Cover your nose in cold air.",
          conditions=(LUNG,)),
    # after surgery
    Entry("wound_bath", "Can I take a bath with the wound?", "bath bathe shower wound stitches dressing wet water",
          "Keep the wound dry until your doctor or nurse says it can get wet. Wash around it with a damp cloth.",
          conditions=(SURG,)),
    Entry("lifting", "When can I lift things or do housework?", "lift lifting heavy housework bucket work back to work",
          "No heavy lifting (like a bucket of water) until your doctor says so. Light work and short walks are good.",
          conditions=(SURG,)),
]

_STOP = set("a an the i my me can could should would will do does is are am it to of in on for and or with be have has "
            "eat drink take okay ok fine allowed good bad please what which how much any some patient he she they "
            "when where why next today tomorrow day one just time go get feel know".split())
_TOKEN = re.compile(r"[a-z]+")


def _stem(w: str) -> str:
    for suffix in ("ing", "es", "s"):
        if len(w) > 4 and w.endswith(suffix):
            return w[: -len(suffix)]
    return w


def _terms(text: str) -> set[str]:
    return {_stem(w) for w in _TOKEN.findall(text.lower()) if w not in _STOP}


_ENTRY_TERMS = {e.id: _terms(f"{e.question} {e.keywords}") for e in GUIDE}
_DF: dict[str, int] = {}
for _ts in _ENTRY_TERMS.values():
    for _t in _ts:
        _DF[_t] = _DF.get(_t, 0) + 1


def _idf(term: str) -> float:
    return math.log(1 + len(GUIDE) / _DF.get(term, 0.5))  # unknown words weigh the most: "pizza" -> no match


def _keys(conditions: list[str]) -> set[str]:
    """The patient's conditions as care-plan template keys ("Type 2 diabetes" -> diabetes)."""
    from app.care_plans import matching_templates
    return set(matching_templates(conditions))


def _applies(e: Entry, conditions: list[str], drugs: list[str]) -> bool:
    if e.conditions and not (_keys(conditions) & set(e.conditions)):
        return False
    return not e.drugs or any(d in " ".join(drugs).lower() for d in e.drugs)


def answer_for(e: Entry, conditions: list[str]) -> tuple[str, str]:
    """(the answer for THIS patient, which conditions it is for). The strictest applying variant wins; none applies ->
    the general answer. Code chooses, so a heart patient never gets the general 'mutton is okay'."""
    keys = _keys(conditions)
    applying = [v for v in e.variants if keys & set(v.conditions)]
    if not applying:
        return e.answer, "general"
    best = max(applying, key=lambda v: v.strictness)   # first listed wins a tie
    return best.answer, "+".join(sorted(keys & set(best.conditions)))


MIN_SCORE = 0.5


def search(question: str, conditions: list[str] | None = None, drugs: list[str] | None = None,
           limit: int = 2) -> list[tuple[Entry, float]]:
    """Best guide entries for an English question. Score = share of the question's (idf-weighted) words the entry covers."""
    q = _terms(question)
    if not q:
        return []
    total = sum(_idf(t) for t in q)
    scored = []
    for e in GUIDE:
        if not _applies(e, conditions or [], drugs or []):
            continue
        score = sum(_idf(t) for t in q & _ENTRY_TERMS[e.id]) / total
        if score >= MIN_SCORE:
            scored.append((e, round(score, 2)))
    return sorted(scored, key=lambda x: -x[1])[:limit]


def topic_matches(question: str, conditions: list[str] | None = None, drugs: list[str] | None = None) -> list[Entry]:
    """Guide entries that share a SPECIFIC word with the question (a word in at most 2 entries: 'sweets', 'pickle',
    'walk'). Used before a doctor ticket: is this clearly a topic the clinic guide covers?"""
    q = _terms(question)
    return [e for e in GUIDE if _applies(e, conditions or [], drugs or [])
            and any(_DF.get(t, 99) <= 2 for t in q & _ENTRY_TERMS[e.id])]


TOP_K = 3
KEYWORD_BONUS = 0.15   # exact food/drink names (pickle, idli...) still help; meaning does most of the work
_vectors = None        # guide entries, embedded once


def _entry_vectors():
    global _vectors
    if _vectors is None:
        from app.knowledge import embedder
        _vectors = embedder.embed([f"{e.question} {e.keywords} {e.answer}" for e in GUIDE], "passage")
    return _vectors


def preload() -> None:
    """Load the search model and embed the guide at call start, so the first question isn't slower."""
    _entry_vectors()


def retrieve(question: str, patient_words: str = "", conditions: list[str] | None = None,
             drugs: list[str] | None = None, k: int = TOP_K) -> list[tuple[Entry, float]]:
    """Top-k guide entries for the patient's question, by meaning. The LLM decides which (if any) answers it."""
    from app.knowledge import embedder

    queries = [q for q in (question.strip(), patient_words.strip()) if q]
    vectors = _entry_vectors() if queries else None
    if vectors is None:
        return search(question, conditions, drugs, limit=k)
    sims = (embedder.embed(queries) @ vectors.T).max(axis=0)
    for e, score in search(question, conditions, drugs, limit=len(GUIDE)):
        sims[GUIDE.index(e)] += KEYWORD_BONUS * score
    ranked = [(GUIDE[i], round(float(sims[i]), 3)) for i in sims.argsort()[::-1]
              if _applies(GUIDE[i], conditions or [], drugs or [])]
    return ranked[:k]
