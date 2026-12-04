"""The bot adapts to each patient over time, in code: voice speed, waits and reply length; readings they can't take;
warning signs that are usual for them. No LLM or speech credits used. Needs Postgres + Redis and seed.py run once."""

import uuid
from types import SimpleNamespace


from app import care_plans
from app.safety import assessment
from app.services.context import usual_signs
from app.voice import adapt


def test_settings_follow_what_was_learned():
    base = adapt.settings_for({})
    slow = adapt.settings_for({"hearing": True, "more_time": True})
    assert slow["pace"] < base["pace"] and slow["max_sentences"] == 2
    assert slow["stop_secs"] == base["stop_secs"] + 1.0 and slow["idle_secs"] > base["idle_secs"]
    assert "very short" in adapt.style_note({"hearing": True}) and adapt.style_note({}) == ""


async def test_doctor_setting_is_never_changed_by_a_call(voice_session):
    pid = voice_session.patient_id
    await adapt.update(pid, {"hearing": False}, source="doctor")
    a = await adapt.update(pid, {"hearing": True, "more_time": True}, source="call summary")
    assert a["hearing"] is False and a["more_time"] is True and "hearing" in a["set_by_doctor"]


def _sym(category, conv, how_bad="mild", trend="same", flags=()):
    return SimpleNamespace(category=category, conversation_id=conv,
                           assessment={"level": 1, "answers": {"how_bad": how_bad, "trend": trend,
                                                               "red_flags_present": list(flags)}})


def test_usual_signs_need_several_calls_and_never_serious():
    plan = care_plans.from_conditions(["Heart failure"])
    calls = [uuid.uuid4() for _ in range(3)]
    assert usual_signs(plan, [_sym("leg_swelling", c) for c in calls]) == ["leg_swelling"]
    assert usual_signs(plan, [_sym("leg_swelling", c) for c in calls[:2]]) == []          # only 2 calls
    assert usual_signs(plan, [_sym("leg_swelling", c) for c in calls] + [_sym("leg_swelling", uuid.uuid4(),
                                                                              trend="worse")]) == []
    assert usual_signs(plan, [_sym("breathless_at_rest", c) for c in calls]) == []        # level 3: never usual


def test_usual_sign_is_still_checked_but_alerts_only_if_serious():
    plan = care_plans.from_conditions(["Heart failure"])
    c = assessment.checklist(plan, "leg_swelling", ["leg_swelling"])
    assert c.usual and c.level == 1
    assert assessment.decide(c, [], "moderate", True, "same").level == 1                # usual: report only
    assert assessment.decide(c, [], "severe", True, "same").level == 2                  # severe: doctor now
    assert assessment.decide(c, [], "mild", True, "worse").level == 2                   # worse: doctor now
    assert assessment.decide(c, ["chest_pain"], "mild", True, "same").level == 3        # red flag: emergency
    normal = assessment.checklist(plan, "leg_swelling")
    assert assessment.decide(normal, [], "moderate", True, "same").level == 2
