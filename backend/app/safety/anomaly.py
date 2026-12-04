"""Anomaly detection over a patient's history: things a single threshold check cannot see.

Pure functions (no DB) so they are easy to test. services/monitoring.py feeds them data and raises alerts.
These are simple, explainable statistics rather than an ML model: every alert says exactly why it fired,
which is what a doctor needs, and they work from day one with no training data.
"""

from dataclasses import dataclass
from datetime import date, timedelta
from statistics import mean, pstdev


@dataclass(frozen=True)
class Finding:
    key: str     # stable id used to de-duplicate alerts, e.g. "rising_sugar_fasting"
    level: int   # 1 = daily report, 2 = SMS doctor
    reason: str
    details: dict


def baseline_deviation(history: list[float], latest: float, label: str, z_limit: float = 2.5,
                       min_points: int = 5, min_jump: float = 0.15) -> Finding | None:
    """Latest reading is far above this patient's own usual level (personal baseline, not population)."""
    if len(history) < min_points:
        return None
    avg, sd = mean(history), pstdev(history)
    if avg <= 0:
        return None
    z = (latest - avg) / sd if sd > 0 else float("inf")
    if z >= z_limit and (latest - avg) / avg >= min_jump:
        return Finding(
            key=f"baseline_{label}",
            level=1,
            reason=f"{label.replace('_', ' ')} {latest:.0f} is unusually high for this patient (usual {avg:.0f} ± {sd:.0f})",
            details={"latest": latest, "baseline_mean": round(avg, 1), "baseline_sd": round(sd, 1), "z": round(z, 2) if sd else None},
        )
    return None


def rising_trend(values: list[float], target_max: float, label: str, run: int = 3, min_rise: float = 0.10) -> Finding | None:
    """Last `run` readings keep going up, the latest is above target, and the total rise is meaningful."""
    if len(values) < run:
        return None
    last = values[-run:]
    increasing = all(b > a for a, b in zip(last, last[1:]))
    rise = (last[-1] - last[0]) / last[0] if last[0] else 0
    if increasing and last[-1] > target_max and rise >= min_rise:
        return Finding(
            key=f"rising_{label}",
            level=1,
            reason=f"{label.replace('_', ' ')} rising for {run} readings in a row: {', '.join(f'{v:.0f}' for v in last)} (target ≤ {target_max:.0f})",
            details={"readings": last, "rise_pct": round(rise * 100, 1), "target_max": target_max},
        )
    return None


def missed_doses(days: dict[date, bool], today: date, streak_limit: int = 2) -> Finding | None:
    """`days` maps date -> True if any dose was missed that day. Fires on N missed days in a row up to today."""
    streak = 0
    d = today
    while days.get(d) is True:
        streak += 1
        d -= timedelta(days=1)
    if streak >= streak_limit:
        return Finding(
            key="missed_doses",
            level=1 if streak < 4 else 2,
            reason=f"Missed medicine doses {streak} days in a row",
            details={"streak_days": streak},
        )
    return None


def change_over_days(points: list[tuple[date, float]], rise: float, days: int, label: str, unit: str = "",
                     level: int = 2) -> Finding | None:
    """The latest value is `rise` or more above the LOWEST value of the `days` days before it (heart failure: weight
    up 2 kg in 3 days = fluid building up)."""
    if len(points) < 2:
        return None
    last_day, last = points[-1]
    window = [v for d, v in points[:-1] if 0 < (last_day - d).days <= days]
    if not window:
        return None
    low = min(window)
    if last - low >= rise:
        return Finding(
            key=f"change_{label}",
            level=level,
            reason=f"{label.replace('_', ' ')} up {last - low:g} {unit} in {days} days ({low:g} -> {last:g})".replace("  ", " "),
            details={"from": low, "to": last, "days": days, "limit": rise},
        )
    return None


def no_recent_readings(last_reading: date | None, today: date, max_gap_days: int = 3) -> Finding | None:
    gap = (today - last_reading).days if last_reading else None
    if gap is None or gap > max_gap_days:
        return Finding(
            key="no_readings",
            level=1,
            reason="No readings recorded" + (f" for {gap} days" if gap is not None else " yet"),
            details={"days_since_last": gap},
        )
    return None
