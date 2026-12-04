"""The doctor's care-plan questions (e.g. pillows at night for heart failure). A live call: the answer "2 pillows" had no
tool but log_symptom, so it started a symptom check; back in the stage the question was asked again, and again saved as
a symptom - the patient was asked about the pillows like a pain. Needs Postgres + Redis and seed.py run once."""


from app import care_plans

def test_plain_string_questions_still_work():
    plan = care_plans.Plan(questions=["Did you walk today?"])
    assert plan.questions[0].id == "q1" and plan.question("q1").ask == "Did you walk today?"


