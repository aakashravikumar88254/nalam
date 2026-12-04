"""Reading limits, checked in Python so escalation never depends on what the LLM says - for ANY reading in a patient's
care plan (app/care_plans): sugar, BP, weight, oxygen, temperature, pain score ...

!!! The template numbers are PLACEHOLDERS - each must be confirmed by a doctor before any real use. !!!
The doctor can override any limit (doctor_rules.thresholds, or the patient's own care plan).

Escalation levels:
  0 = in range, nothing to do
  1 = add to the doctor's daily report
  2 = SMS the doctor right away
  3 = emergency: tell patient to call 108, call family, alert doctor
"""

from dataclasses import dataclass

from app.care_plans import Band, ReadingDef


@dataclass(frozen=True)
class Assessment:
    status: str  # VitalStatus value
    level: int   # 0-3
    reason: str


def _field_level(v: float, b: Band) -> tuple[int, str, str]:
    """(level, status, which limit) for one number."""
    if b.critical_low is not None and v < b.critical_low:
        return 3, "critical_low", f"dangerously low (< {b.critical_low:g})"
    if b.critical_high is not None and v >= b.critical_high:
        return 3, "critical_high", f"dangerously high (>= {b.critical_high:g})"
    if b.low is not None and v < b.low:
        return 2, "low", f"low (< {b.low:g})"
    if b.high is not None and v >= b.high:
        return 2, "high", f"very high (>= {b.high:g})"
    if b.target_high is not None and v > b.target_high:
        return 1, "above_target", f"above target ({b.target_high:g})"
    if b.target_low is not None and v < b.target_low:
        return 1, "below_target", f"below target ({b.target_low:g})"
    return 0, "normal", "in range"


def assess(r: ReadingDef, values: dict, context: str | None = None) -> Assessment:
    """The worst field decides (BP 150/115: the lower number is very high -> level 2)."""
    worst = (0, "normal", "in range", "")
    for field in r.fields:
        v = values.get(field)
        if v is None:
            continue
        level, status, why = _field_level(float(v), r.band(field, context))
        if level > worst[0]:
            worst = (level, status, why, field)
    level, status, why, field = worst
    which = f" ({r.field_say.get(field, field)})" if level and len(r.fields) > 1 else ""
    return Assessment(status, level, f"{r.text(values, context)} is {why}{which}")


def out_of_range(r: ReadingDef, values: dict) -> str | None:
    """A number no reading can have = misheard. Returns what to ask again, or None."""
    for field in r.fields:
        v = values.get(field)
        if not isinstance(v, (int, float)) or isinstance(v, bool):
            return f"the {r.field_say.get(field, field)}" if len(r.fields) > 1 else "the number"
        lo, hi = r.valid.get(field, (float("-inf"), float("inf")))
        if not lo <= v <= hi:
            return "the reading"
    if r.first_larger and len(r.fields) >= 2 and not values[r.fields[0]] > values[r.fields[1]]:
        return f"which is the {r.field_say.get(r.fields[0], 'first number')}"
    return None
