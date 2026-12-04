"""Second check on reading numbers before they are saved.

The voice LLM decides the numbers it passes to log_reading. The judge (agent/judge.py) reads the patient's own words
independently, in parallel with the LLM, and lists the readings the PATIENT stated (including self-corrections:
"120... no, 100"). log_reading saves only when both agree; if they disagree the agent asks the patient to repeat it.
Fail-safe: no judge result (slow, down, rate-limited) = log_reading behaves exactly as before (LLM numbers only).
"""

import asyncio
from dataclasses import dataclass

WAIT_IN_TOOL_S = 1.0   # max extra wait inside log_reading for the judge (it normally finished long before)


async def latest(ctx) -> dict | None:
    """The judge's verdict for the latest patient turn, or None."""
    task = getattr(ctx, "judge_task", None)
    if task is None:
        return None
    try:
        verdict = await asyncio.wait_for(asyncio.shield(task), WAIT_IN_TOOL_S)
    except Exception:  # noqa: BLE001  timeout / judge failed: no second check
        return None
    return verdict if isinstance(verdict, dict) else None


@dataclass
class Verdict:
    status: str                    # "match" | "mismatch" | "no_check"
    heard: str = ""                # what the judge heard, for the agent's instruction
    corrected: bool = False        # the judge saw a self-correction


def _same(a, b) -> bool:
    try:
        return abs(float(a) - float(b)) < 0.05
    except (TypeError, ValueError):
        return False


def compare(kind: str, values: dict, check: dict | None) -> Verdict:
    """The LLM's numbers (by field) vs the judge's readings of the same kind."""
    if not check:
        return Verdict("no_check")
    same_kind = [r for r in check.get("readings") or [] if r.get("kind") == kind and isinstance(r.get("values"), dict)]
    if not same_kind:
        return Verdict("no_check")  # the patient's own words fell outside the window, or it's not this kind
    heard = " and ".join("/".join(str(v) for v in r["values"].values()) for r in same_kind)
    for r in same_kind:
        if all(_same(values.get(f), r["values"].get(f)) for f in values):
            return Verdict("match", heard, corrected=bool(r.get("corrected_from")))
    return Verdict("mismatch", heard)
