from datetime import date, timedelta

import pytest

from app import care_plans
from app.safety import anomaly, danger_words, thresholds


# ---------- thresholds ----------

def _plan(conditions=("Type 2 diabetes", "Hypertension"), doctor=None):
    return care_plans.resolve(None, list(conditions), doctor)


@pytest.mark.parametrize(
    "mgdl,context,status,level",
    [
        (45, "random", "critical_low", 3),
        (65, "fasting", "low", 2),
        (110, "fasting", "normal", 0),
        (150, "fasting", "above_target", 1),
        (150, "post_meal", "normal", 0),
        (320, "random", "high", 2),
        (450, "random", "critical_high", 3),
    ],
)
def test_sugar(mgdl, context, status, level):
    a = thresholds.assess(_plan().reading("sugar"), {"value": mgdl}, context)
    assert (a.status, a.level) == (status, level)


@pytest.mark.parametrize(
    "sys,dia,status,level",
    [
        (120, 80, "normal", 0),
        (150, 92, "above_target", 1),
        (182, 100, "high", 2),
        (170, 112, "high", 2),
        (205, 115, "critical_high", 3),
        (85, 55, "low", 2),
    ],
)
def test_bp(sys, dia, status, level):
    a = thresholds.assess(_plan().reading("bp"), {"systolic": sys, "diastolic": dia})
    assert (a.status, a.level) == (status, level)


def test_doctor_override_changes_threshold():
    # Doctor wants an SMS from 250 instead of 300 (new format, and the format saved before care plans)
    sugar = {"value": 270}
    assert thresholds.assess(_plan(doctor={"sugar": {"value": {"high": 250}}}).reading("sugar"), sugar, "random").level == 2
    assert thresholds.assess(_plan(doctor={"sugar": {"high": 250}}).reading("sugar"), sugar, "random").level == 2
    assert thresholds.assess(_plan().reading("sugar"), sugar, "random").level == 1
    old_bp = _plan(doctor={"bp": {"high_systolic": 170, "high_diastolic": 105}}).reading("bp")
    assert thresholds.assess(old_bp, {"systolic": 172, "diastolic": 80}).level == 2
    # Unknown keys are ignored, not merged
    assert _plan(doctor={"sugar": {"bogus": 1}}).reading("sugar").band("value") == _plan().reading("sugar").band("value")


def test_any_condition_gets_its_readings_and_signs():
    hf = _plan(["Heart failure"])
    assert [r.kind for r in hf.readings] == ["weight", "pulse"]
    assert {"breathless_lying_flat", "leg_swelling", "chest_pain", "stroke_signs"} <= {w.id for w in hf.all_signs()}
    assert thresholds.assess(hf.reading("pulse"), {"value": 38}).level == 3
    copd = _plan(["COPD"])
    assert thresholds.assess(copd.reading("spo2"), {"value": 90}).status == "low"
    assert _plan(["Post-op knee surgery"]).reading("pain") is not None
    assert _plan(["Migraine"]).readings == []                    # no template: only the universal warning signs
    assert _plan(["Migraine"]).reading("temperature") is not None  # but a reported reading is still understood


def test_reading_sanity_checks():
    bp = _plan().reading("bp")
    assert thresholds.out_of_range(bp, {"systolic": 80, "diastolic": 120})       # smaller number first
    assert thresholds.out_of_range(bp, {"systolic": 120, "diastolic": None})     # one number missing
    assert thresholds.out_of_range(_plan().reading("sugar"), {"value": 950})
    assert thresholds.out_of_range(bp, {"systolic": 130, "diastolic": 80}) is None


def test_weight_rise_over_days():
    d = date(2026, 11, 25)
    pts = [(d - timedelta(days=3), 62.0), (d - timedelta(days=2), 62.9), (d - timedelta(days=1), 63.6), (d, 64.4)]
    f = anomaly.change_over_days(pts, 2, 3, "weight", "kg")
    assert f and f.level == 2 and "2.4" in f.reason
    assert anomaly.change_over_days(pts[:2], 2, 3, "weight") is None


# ---------- danger words ----------

def categories(text):
    return {(m.category, m.negated) for m in danger_words.scan(text)}


@pytest.mark.parametrize(
    "text,category",
    [
        ("I have chest pain since morning", "chest_pain"),
        ("Amma ku nenju vali irukku", "chest_pain"),
        ("நெஞ்சு வலி இருக்கு", "chest_pain"),
        ("seene mein dard ho raha hai", "chest_pain"),
        ("मुझे सीने में दर्द है", "chest_pain"),
        ("moochu vida mudiyala", "breathless"),
        ("saans nahi aa rahi", "breathless"),  # contains "nahi" as part of the phrase, must NOT be negated
        ("yesterday I fainted in the bathroom", "fainted"),
        ("I want to die", "self_harm"),
    ],
)
def test_danger_detected(text, category):
    assert (category, False) in categories(text)


@pytest.mark.parametrize(
    "text,category",
    [
        ("no chest pain", "chest_pain"),
        ("nenju vali illa", "chest_pain"),
        ("नहीं, सीने में दर्द नहीं है", "chest_pain"),
    ],
)
def test_negated_danger_is_flagged_not_dropped(text, category):
    assert (category, True) in categories(text)


def test_negation_in_other_clause_does_not_hide_danger():
    assert ("chest_pain", False) in categories("No fever, but chest pain since morning")


def test_normal_sentence_has_no_danger():
    assert danger_words.scan("I took my tablets and sugar was 120 today") == []


def test_only_emergencies_are_in_the_word_list():
    # dizziness etc. are care-plan warning signs, recognised by the judge - not in the backup list
    assert danger_words.scan("thala suthudhu") == []
    assert {level for level, _ in danger_words.DANGER_PHRASES.values()} == {3}


# ---------- anomaly ----------

def test_baseline_deviation():
    hist = [140, 135, 145, 138, 142, 139, 141]
    assert anomaly.baseline_deviation(hist, 210, "fasting_sugar") is not None
    assert anomaly.baseline_deviation(hist, 146, "fasting_sugar") is None
    assert anomaly.baseline_deviation(hist[:3], 300, "fasting_sugar") is None  # not enough history


def test_rising_trend():
    assert anomaly.rising_trend([120, 150, 170, 195], 130, "fasting_sugar") is not None
    assert anomaly.rising_trend([120, 125, 127], 130, "fasting_sugar") is None  # below target
    assert anomaly.rising_trend([150, 190, 170], 130, "fasting_sugar") is None  # not monotonic


def test_missed_doses():
    today = date(2026, 11, 25)
    days = {today: True, today - timedelta(days=1): True, today - timedelta(days=2): False}
    f = anomaly.missed_doses(days, today)
    assert f and f.details["streak_days"] == 2 and f.level == 1
    assert anomaly.missed_doses({today: True}, today) is None


def test_no_recent_readings():
    today = date(2026, 11, 25)
    assert anomaly.no_recent_readings(today - timedelta(days=5), today) is not None
    assert anomaly.no_recent_readings(today - timedelta(days=1), today) is None
    assert anomaly.no_recent_readings(None, today) is not None


# ---------- provider fallback ----------

def test_tool_history_is_flattened_for_gemini_and_unsigned_for_others():
    from app.agent.llm import _portable
    groq_turn = [
        {"role": "user", "content": "sugar 165"},
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "log_reading", "arguments": '{"kind":"sugar","value":165}'}}]},
        {"role": "tool", "tool_call_id": "c1", "content": '{"saved":true}'},
    ]
    gem = _portable(groq_turn, "gemini")
    assert [m["role"] for m in gem] == ["user", "system"]
    assert "log_reading" in gem[1]["content"] and "saved" in gem[1]["content"]
    assert _portable(groq_turn, "groq") == groq_turn

    gemini_turn = [{**groq_turn[1], "tool_calls": [{**groq_turn[1]["tool_calls"][0], "extra_content": {"google": {"thought_signature": "x"}}}]}]
    assert "extra_content" not in _portable(gemini_turn, "groq")[0]["tool_calls"][0]
    assert _portable(gemini_turn, "gemini") == gemini_turn


def test_tamil_list_then_negation_is_a_denial():
    # A simulated call: this denial (chest pain OR breathing trouble - none) sent the patient to 108.
    from app.safety.danger_words import scan
    assert all(m.negated for m in scan("எனக்கு நெஞ்சு வலியோ, மூச்சு விடுறதுல சிரமமோ எதுவுமே இல்லை."))
    assert all(m.negated for m in scan("chest pain or breathlessness, none"))
    assert all(m.negated for m in scan("மயக்கம் எல்லாம் போயிருச்சுங்க."))            # gone
    assert not any(m.negated for m in scan("நெஞ்சு வலியோ, மூச்சு திணறலோ இருக்கு"))   # present
    found = {m.category: m.negated for m in scan("நெஞ்சு வலி இல்ல, ஆனா மூச்சு வாங்குது")}
    assert found == {"chest_pain": True, "breathless": False}
    assert all(m.negated for m in scan("the chest pain is gone now"))


def test_chest_and_breath_said_in_other_words():
    """A simulated call (judge rate-limited): 'chest very painful, hard to breathe' matched nothing - no emergency."""
    from app.safety.danger_words import scan
    said = ("ஆயிரத்து தொள்ளாயிரத்து ஐம்பத்து ரெண்டு. அம்மா, எனக்கு இப்போ இருபது நிமிஷமா நெஞ்சுல ரொம்ப வலியா "
            "இருக்குதுங்க, மூச்சு விடவும் கஷ்டமா இருக்கு")
    assert {m.category for m in scan(said) if not m.negated} == {"chest_pain", "breathless"}
    for text in ["நெஞ்சுல வலி", "நெஞ்சு பாரமா இருக்கு", "nenjula romba vali", "my chest really hurts", "hard to breathe"]:
        assert any(not m.negated for m in scan(text)), text
    for text in ["நெஞ்சுல வலி எதுவும் இல்லைங்க", "மூச்சு விட கஷ்டம் இல்ல"]:
        assert all(m.negated for m in scan(text)) and scan(text), text           # a denial: confirm, don't escalate
    for text in ["நெஞ்சுக்கு நல்லது", "கால் வலி இருக்கு", "மூச்சு பயிற்சி பண்ணேன்"]:
        assert scan(text) == [], text
