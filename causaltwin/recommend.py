"""Smallest-intervention recommender.

For each setpoint we find the smallest change that brings the failure risk
below the target. "Safe" mode requires the UPPER end of the 90% interval to be
below target, not just the average. Each change has an operating cost
(e.g. cutting speed loses throughput), and we pick the cheapest that works.
Levers that cannot move the risk are reported as "no meaningful effect".
"""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from .scm import CausalTwin
from .simulator import CONTROL_BOUNDS, CONTROLS, UNITS

# Cost per unit of change (relative operating cost; easy to configure per site).
DEFAULT_COSTS = {
    "valve": 1.0,      # opening the bypass valve: small efficiency loss
    "speed_sp": 4.0,   # cutting speed: lost throughput
    "coolant": 0.3,    # more coolant: pump energy only
}


@dataclass
class Option:
    control: str
    current: float
    proposed: float | None
    change: float | None
    change_pct: float | None
    risk: float | None
    risk_lo: float | None
    risk_hi: float | None
    cost: float | None
    feasible: bool
    note: str

    def as_dict(self):
        d = self.__dict__.copy()
        for k, v in d.items():
            if isinstance(v, float):
                d[k] = round(v, 4)
        d["unit"] = UNITS[self.control]
        return d


def recommend(twin: CausalTwin, history: pd.DataFrame, target: float = 0.20, safe: bool = True,
              horizon: int = 60, costs: dict | None = None, min_effect: float = 0.02,
              n_paths: int = 250, tol: float = 0.5) -> dict:
    costs = costs or DEFAULT_COSTS
    base = twin.what_if(history, horizon=horizon, n_paths=n_paths)
    now = history.iloc[-1]

    def score(r):
        return r.hi if safe else r.mean

    options = []
    for c in CONTROLS:
        cur = float(now[c])
        lo_b, hi_b = CONTROL_BOUNDS[c]
        # which direction lowers risk? test both ends of the allowed range
        ends = {}
        for end in (lo_b, hi_b):
            if abs(end - cur) > 1e-9:
                ends[end] = twin.what_if(history, {c: end}, horizon, n_paths)
        if not ends:
            continue
        best_end = min(ends, key=lambda e: ends[e].mean)
        best_r = ends[best_end]
        if base.mean - best_r.mean < min_effect:
            options.append(Option(c, cur, None, None, None, best_r.mean, best_r.lo, best_r.hi, None, False,
                                  f"no meaningful effect: even {best_end:g} {UNITS[c]} changes risk by "
                                  f"{100 * (best_r.mean - base.mean):+.1f} pts"))
            continue
        if score(best_r) > target:
            options.append(Option(c, cur, best_end, best_end - cur, 100 * (best_end - cur) / cur,
                                  best_r.mean, best_r.lo, best_r.hi, abs(best_end - cur) * costs[c], False,
                                  "cannot reach target alone within safe limits"))
            continue
        # bisection on the size of the change (risk is monotone in one lever)
        a, b = cur, best_end
        rb = best_r
        while abs(b - a) > tol:
            m = (a + b) / 2
            rm = twin.what_if(history, {c: m}, horizon, n_paths)
            if score(rm) <= target:
                b, rb = m, rm
            else:
                a = m
        options.append(Option(c, cur, b, b - cur, 100 * (b - cur) / cur, rb.mean, rb.lo, rb.hi,
                              abs(b - cur) * costs[c], True, "reaches target"))

    feasible = sorted([o for o in options if o.feasible], key=lambda o: o.cost)
    return {"baseline": base.as_dict(), "target": target, "safe_mode": safe, "horizon_min": horizon,
            "cost_units": "relative operating cost points = |change| x per-unit weight "
                          f"({', '.join(f'{k} {v}/unit' for k, v in costs.items())}); lower is cheaper",
            "best": feasible[0].as_dict() if feasible else None,
            "options": [o.as_dict() for o in sorted(options, key=lambda o: (not o.feasible, o.cost or 1e9))]}
