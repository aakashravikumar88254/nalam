"""Care plans: WHAT the bot checks for each patient, as data (any condition), not code.

A plan lists the readings to ask for (with their limits), the warning signs to listen for, extra questions and how to
talk with the person. A patient gets the plan the doctor saved for them (table care_plans) or, if there is none, one
built from the templates in templates/*.yaml that match their conditions. Code only applies the plan: the flow asks
for the readings, thresholds.assess() turns a number into a level, assessment.decide() turns symptom answers into a
level, and the judge (agent/judge.py) says which warning sign the patient described.

!!! DRAFT clinical content: every template number and sign must be reviewed by the clinic's doctor. !!!
"""

import re
from functools import lru_cache
from pathlib import Path

import yaml
from pydantic import BaseModel, Field, field_validator

TEMPLATES_DIR = Path(__file__).parent / "templates"
BOUNDS = ("critical_low", "low", "target_low", "target_high", "high", "critical_high")


class Band(BaseModel):
    """Limits for one number. Lows: below = that level. high / critical_high: at or above. target_high: above."""
    critical_low: float | None = None   # level 3
    low: float | None = None            # level 2
    target_low: float | None = None     # level 1
    target_high: float | None = None    # level 1
    high: float | None = None           # level 2
    critical_high: float | None = None  # level 3


class Change(BaseModel):
    """A rise of `rise` within `days` days (e.g. heart failure: +2 kg in 3 days) -> alert `level`."""
    field: str = "value"
    rise: float
    days: int
    level: int = 2


class ReadingDef(BaseModel):
    kind: str                                   # stable id: "bp", "sugar", "weight", "spo2" ...
    say: dict[str, str]                         # what to call it in each language: {"en": "weight", "ta": "எடை"}
    unit: str = ""
    fields: list[str] = ["value"]               # one number, or e.g. ["systolic", "diastolic"]
    field_say: dict[str, str] = {}              # "upper number" / "lower number"
    first_larger: bool = False                  # BP: the first number must be bigger than the second
    valid: dict[str, tuple[float, float]] = {}  # numbers outside are a mishearing: ask again
    contexts: list[str] = []                    # e.g. fasting / post_meal / random
    default_context: str | None = None
    trend_context: str | None = None            # the context used for trends (fasting sugar)
    levels: dict[str, dict[str, Band]] = {}     # context ("*" = any) -> field -> limits
    change: Change | None = None
    how_often: str = "every_call"               # every_call | daily | when_measured
    ask_hint: str = ""                          # how a nurse would ask (English, for the LLM)

    def name(self, lang: str = "en") -> str:
        return self.say.get(lang) or self.say.get("en") or self.kind

    def band(self, field: str, context: str | None = None) -> Band:
        base = (self.levels.get("*") or {}).get(field, Band())
        extra = (self.levels.get(context or "") or {}).get(field)
        if not extra:
            return base
        return Band(**{**base.model_dump(), **extra.model_dump(exclude_none=True)})

    def text(self, values: dict, context: str | None = None) -> str:
        nums = "/".join(_num(values.get(f)) for f in self.fields)
        ctx = f" ({context.replace('_', ' ')})" if context else ""
        return f"{self.name()} {nums} {self.unit}".strip() + ctx


class WarningSign(BaseModel):
    id: str
    say: str          # English description, for the judge and the nurse-style check
    level: int = 2    # 1 = doctor's report, 2 = doctor told now, 3 = emergency


class Question(BaseModel):
    """A question the doctor wants asked on every call. The answer is saved with record_answer (not as a symptom)."""
    id: str
    ask: str                    # English, for the LLM: what to find out
    concern_if: str = ""        # English: which answer is worrying ("more pillows than usual")
    sign: str | None = None     # a worrying answer = this warning sign (alert + symptom check); none = doctor's report


class Plan(BaseModel):
    names: list[str] = []
    readings: list[ReadingDef] = []
    warning_signs: list[WarningSign] = []
    questions: list[Question] = []
    talk_style: str = ""
    learn_usual: bool = True   # a warning sign reported on many calls, never serious = how they usually are (no alert)

    @field_validator("questions", mode="before")
    @classmethod
    def _plain_questions(cls, v):
        """Plans saved before questions had ids: a plain string becomes a question with id q1, q2 ..."""
        return [{"id": f"q{i}", "ask": q} if isinstance(q, str) else q for i, q in enumerate(v or [], 1)]

    def question(self, qid: str) -> "Question | None":
        return next((q for q in self.questions if q.id == qid), None)

    def reading(self, kind: str) -> ReadingDef | None:
        return next((r for r in self.readings if r.kind == kind), None) or library().get(kind)

    def sign(self, sign_id: str) -> WarningSign | None:
        return next((w for w in self.all_signs() if w.id == sign_id), None)

    def all_signs(self) -> list[WarningSign]:
        own = {w.id for w in self.warning_signs}
        return self.warning_signs + [w for w in UNIVERSAL_SIGNS if w.id not in own]


# Asked about for every patient, whatever the plan (BE-FAST stroke signs, heart, lungs, fainting).
UNIVERSAL_SIGNS = [
    WarningSign(id="chest_pain", say="chest pain, pressure or heaviness", level=3),
    WarningSign(id="breathless", say="trouble breathing", level=3),
    WarningSign(id="fainted", say="fainted, blacked out or fell", level=3),
    WarningSign(id="stroke_signs", say="stroke signs: face drooping, weakness or numbness on one side, slurred speech, or "
                                       "sudden loss of vision", level=3),
]
RED_FLAG_LEVEL = 3


class Template(Plan):
    name: str
    match: list[str] = Field(default_factory=list)


def _num(v) -> str:
    if v is None:
        return "?"
    return str(int(v)) if float(v).is_integer() else f"{float(v):g}"


@lru_cache
def templates() -> dict[str, Template]:
    out = {}
    for path in sorted(TEMPLATES_DIR.glob("*.yaml")):
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        out[path.stem] = Template(**data)
    return out


@lru_cache
def library() -> dict[str, ReadingDef]:
    """Every reading any template knows: a patient may report one that isn't in their own plan (e.g. a temperature)."""
    lib: dict[str, ReadingDef] = {}
    for t in templates().values():
        for r in t.readings:
            lib.setdefault(r.kind, r)
    return lib


def matching_templates(conditions: list[str]) -> list[str]:
    text = " ".join(conditions or []).lower()
    return [key for key, t in templates().items()
            if any(re.search(rf"(?<![a-z]){re.escape(m.lower())}(?![a-z])", text) for m in t.match)]


def merge(parts: list[Plan]) -> Plan:
    plan = Plan()
    for p in parts:
        plan.names += [n for n in p.names if n not in plan.names]
        plan.readings += [r for r in p.readings if not any(x.kind == r.kind for x in plan.readings)]
        plan.warning_signs += [w for w in p.warning_signs if not any(x.id == w.id for x in plan.warning_signs)]
        plan.questions += [q for q in p.questions if not any(x.id == q.id for x in plan.questions)]
        plan.talk_style = "; ".join(x for x in (plan.talk_style, p.talk_style) if x)
    return plan


def from_conditions(conditions: list[str]) -> Plan:
    parts = []
    for key in matching_templates(conditions):
        t = templates()[key].model_copy(deep=True)   # the templates are cached: never hand them out to be edited
        parts.append(Plan(names=[t.name], readings=t.readings, warning_signs=t.warning_signs, questions=t.questions,
                          talk_style=t.talk_style))
    return merge(parts)


# Doctor rules saved before care plans: {"sugar": {"high": 300}}, {"bp": {"high_systolic": 170}}.
_LEGACY = {
    "sugar": {"critical_low": ("value", "critical_low", 0), "low": ("value", "low", 0),
              "target_post_meal_max": ("value", "target_high", 0), "high": ("value", "high", 1),
              "critical_high": ("value", "critical_high", 1)},
    "bp": {f"{b}_{f}": (f, b, 0) for b in ("low", "high", "critical") for f in ("systolic", "diastolic")}
          | {f"target_{f}_max": (f, "target_high", 0) for f in ("systolic", "diastolic")},
}


def _doctor_overrides(raw: dict | None) -> dict[str, dict[str, dict]]:
    """-> {kind: {field: {bound: number}}}. Accepts the new format and the old sugar/BP one."""
    out: dict[str, dict[str, dict]] = {}
    for kind, values in (raw or {}).items():
        if not isinstance(values, dict):
            continue
        for key, v in values.items():
            if isinstance(v, dict):                       # new: {"bp": {"systolic": {"high": 170}}}
                out.setdefault(kind, {}).setdefault(key, {}).update(v)
            elif kind in _LEGACY and key in _LEGACY[kind]:  # old: {"sugar": {"high": 300}} ("above 300")
                field, bound, shift = _LEGACY[kind][key]
                bound = "critical_high" if bound == "critical" else bound
                out.setdefault(kind, {}).setdefault(field, {})[bound] = v + shift
    return out


def resolve(stored: dict | None, conditions: list[str], doctor_thresholds: dict | None = None) -> Plan:
    """The plan for one patient: the doctor's saved plan, else the templates for their conditions; then the doctor's
    own limits (doctor_rules.thresholds) on top."""
    plan = Plan(**stored).model_copy(deep=True) if stored else from_conditions(conditions)
    for kind, fields in _doctor_overrides(doctor_thresholds).items():
        r = next((x for x in plan.readings if x.kind == kind), None)
        if r is None:
            continue
        star = r.levels.setdefault("*", {})
        for field, bounds in fields.items():
            star[field] = Band(**{**star.get(field, Band()).model_dump(), **bounds})
    return plan


def plan_of(context: dict) -> Plan:
    """The resolved plan stored in a patient context (services/context.py)."""
    return Plan(**(context.get("care_plan") or {}))
