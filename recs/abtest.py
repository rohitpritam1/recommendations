"""Sample size and duration for the online A/B test. Every input is an assumption, stated in the output."""
from __future__ import annotations

import math
from statistics import NormalDist


def sample_size_per_arm(p0: float, rel_lift: float, alpha: float = 0.05, power: float = 0.8) -> int:
    """Users per arm to detect a change from p0 to p0*(1+rel_lift) in a conversion rate (two-sided z test)."""
    p1 = p0 * (1 + rel_lift)
    z = NormalDist().inv_cdf
    var = p0 * (1 - p0) + p1 * (1 - p1)
    return math.ceil((z(1 - alpha / 2) + z(power)) ** 2 * var / (p1 - p0) ** 2)


def duration_weeks(n_per_arm: int, enrolled_per_arm_per_week: int, follow_up_weeks: int = 1, min_weeks: int = 2) -> int:
    """Weeks to enrol n users per arm, plus the follow-up window for the last enrolled user, never under min_weeks."""
    enrol = math.ceil(n_per_arm / enrolled_per_arm_per_week)
    return max(enrol + follow_up_weeks, min_weeks)


ASSUMPTIONS = {
    "metric": "share of enrolled users who start playing at least one title from the home row within 7 days of enrolment",
    "population": "existing users with 10 or more known positives (users below that get the popularity fallback and are a separate guardrail segment)",
    "baseline_rate_p0": 0.30,
    "eligible_users_per_arm_per_week": 30_000,
    "alpha": 0.05,
    "power": 0.80,
    "follow_up_weeks": 1,
    "min_weeks": 2,
}


def plan() -> dict:
    a = ASSUMPTIONS
    rows = []
    for lift in (0.02, 0.03, 0.05):
        n = sample_size_per_arm(a["baseline_rate_p0"], lift, a["alpha"], a["power"])
        rows.append({
            "relative_lift": lift,
            "absolute_lift": round(a["baseline_rate_p0"] * lift, 5),
            "users_per_arm": n,
            "weeks": duration_weeks(n, a["eligible_users_per_arm_per_week"], a["follow_up_weeks"], a["min_weeks"]),
        })
    return {"assumptions": a, "scenarios": rows}


if __name__ == "__main__":
    import json

    print(json.dumps(plan(), indent=2))
