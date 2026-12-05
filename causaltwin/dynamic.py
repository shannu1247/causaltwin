"""Dynamic causal graph: keep the causal picture correct while the plant changes.

Event-driven, as a production system would run it:

1. Drift monitor (every hour, cheap). The current twin says how many trips it
   expects from the real sensor readings. A Poisson CUSUM accumulates evidence
   that trips come faster than expected. Crossing the threshold = drift alarm.
2. Change point. The alarm's CUSUM run tells WHEN the change began.
3. Regime test (on alarm, then every 6 h). For each physical variable that is
   not yet a cause of trips: does "X after the change point" improve the trip
   model (logistic likelihood-ratio test using all history)? The strongest one
   is added when it wins twice in a row; the rest are re-tested given it
   (forward selection, so look-alike sensors are not all added at once).
4. Update. The trip equation is refitted on post-change data with the new graph.
   The physics equations did not change, so they are kept.
Each accepted change is a new graph version.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.stats import chi2
from sklearn.preprocessing import StandardScaler

from .discovery import Edge, _logit, _loglik
from .scm import CausalTwin
from .simulator import CONTROLS, TARGET


@dataclass
class DynamicResult:
    monitor: pd.DataFrame                       # hourly: observed, expected, cusum
    alarm_time: pd.Timestamp | None = None
    change_point: pd.Timestamp | None = None
    checks: list = field(default_factory=list)  # regime-test results over time
    new_edges: list = field(default_factory=list)
    detected_time: pd.Timestamp | None = None
    versions: list = field(default_factory=list)  # [{"time", "label", "trip_causes"}]


def expected_hazard(twin: CausalTwin, obs: pd.DataFrame) -> pd.Series:
    """Per-minute trip probability the twin assigns, given what really happened."""
    nm = twin.members[0][TARGET]
    if not nm.parents:
        return pd.Series(1.0 / (1.0 + np.exp(-nm.intercept)), index=obs.index)
    X = np.column_stack([obs[s].shift(lag).to_numpy() for s, lag in nm.parents])
    z = ((X - nm.mean) / nm.sd) @ nm.coef + nm.intercept
    return pd.Series(1.0 / (1.0 + np.exp(-z)), index=obs.index).fillna(0.0)


def cusum_monitor(twin: CausalTwin, obs: pd.DataFrame, from_row: int, k: float = 2.0, h: float = 5.0,
                  bin_rows: int = 60) -> tuple[pd.DataFrame, pd.Timestamp | None, pd.Timestamp | None]:
    """Poisson CUSUM for 'trip rate is k times what the twin expects'.
    Returns hourly table, alarm time and estimated change point."""
    lam = expected_hazard(twin, obs).iloc[from_row:]
    trips = obs[TARGET].iloc[from_row:]
    nb = len(lam) // bin_rows
    rows, s, last_zero, alarm, cp = [], 0.0, None, None, None
    for b in range(nb):
        sl = slice(b * bin_rows, (b + 1) * bin_rows)
        n, e = float(trips.iloc[sl].sum()), float(lam.iloc[sl].sum())
        s = max(0.0, s + n * np.log(k) - (k - 1) * e)
        t = lam.index[(b + 1) * bin_rows - 1]
        if s == 0.0:
            last_zero = t
        if alarm is None and s > h:
            alarm, cp = t, last_zero
        rows.append({"time": t, "observed": n, "expected": e, "cusum": s})
    return pd.DataFrame(rows), alarm, cp


def regime_test(obs: pd.DataFrame, current_causes: list[str], change_idx: int, end_idx: int,
                alpha: float = 0.001) -> list[dict]:
    """Which physical variable became a cause of trips after the change point?"""
    df = obs.iloc[:end_idx]
    phys = [c for c in obs.columns if c not in CONTROLS and c != TARGET]
    post = (np.arange(len(df)) >= change_idx).astype(float)[1:]
    y = df[TARGET].to_numpy()[1:]
    lagged = df[phys].shift(1).iloc[1:]
    scaler = StandardScaler().fit(lagged)
    Z = pd.DataFrame(scaler.transform(lagged), columns=phys)
    base_cols = [Z[c].to_numpy() for c in current_causes] + [post]   # allow a rate jump too
    X0 = np.column_stack(base_cols)
    ll0 = _loglik(X0, y)
    out = []
    for c in phys:
        if c in current_causes:
            continue
        X1 = np.column_stack([X0, Z[c].to_numpy() * post])
        lr = 2 * (_loglik(X1, y) - ll0)
        p = float(chi2.sf(max(lr, 0.0), 1))
        coef = float(_logit(X1, y).coef_[0][-1])
        out.append({"variable": c, "p_value": p, "coef_after_change": coef, "significant": p < alpha})
    return sorted(out, key=lambda r: r["p_value"])


def run_dynamic(obs: pd.DataFrame, twin: CausalTwin, commission_rows: int, check_every: int = 360,
                confirm: int = 2) -> DynamicResult:
    """`twin` = the commissioning twin, fitted on the first `commission_rows` minutes."""
    mon, alarm, cp = cusum_monitor(twin, obs, from_row=commission_rows)
    causes = sorted({s for s, _ in twin.parents.get(TARGET, [])})
    res = DynamicResult(mon, alarm, cp, versions=[{"time": str(obs.index[commission_rows - 1]),
                                                   "label": "v1 commissioning graph", "trip_causes": causes}])
    if alarm is None:
        return res
    c_idx = obs.index.get_loc(cp) if cp is not None else commission_rows
    streak: dict = {}
    for end in range(obs.index.get_loc(alarm) + 1, len(obs) + 1, check_every):
        tests = regime_test(obs, causes, c_idx, end)
        t = obs.index[end - 1]
        res.checks.append({"time": str(t), "tests": tests})
        best = tests[0] if tests else None
        for r in tests:   # only the strongest candidate builds a streak (forward selection)
            streak[r["variable"]] = streak.get(r["variable"], 0) + 1 if (r is best and r["significant"]) else 0
        if best and streak.get(best["variable"], 0) >= confirm:
            v = best["variable"]
            causes = sorted(set(causes) | {v})
            res.new_edges.append((v, TARGET))
            res.detected_time = res.detected_time or t
            res.versions.append({"time": str(t), "label": f"v{len(res.versions) + 1}: added {v} -> trip",
                                 "trip_causes": causes})
            streak = {}
    return res


def updated_twin(twin: CausalTwin, obs: pd.DataFrame, res: DynamicResult) -> CausalTwin:
    """Refit only the trip equation on post-change data, with the new causes added."""
    import copy
    new = copy.deepcopy(twin)
    if not res.new_edges:
        return new
    for s, t in res.new_edges:
        new.graph.edges.append(Edge(s, t, [1], 0.0, 0.0, 1.0))
        new.parents[t] = sorted(set(new.parents[t]) | {(s, 1)})
    c_idx = obs.index.get_loc(res.change_point)
    post = obs.iloc[c_idx:]
    design = new._design(post, TARGET)
    idx = np.arange(new.tau, len(post))
    rng = np.random.default_rng(0)
    for k, member in enumerate(new.members):
        sample = idx if k == 0 else rng.choice(idx, size=len(idx), replace=True)
        member[TARGET] = new._fit_node(TARGET, design, sample)
    return new
