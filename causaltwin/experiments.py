"""Intervention experiments: settle uncertain causal edges by TESTING them.

Passive data can only say "these move together". To prove "changing X changes Y",
you change X on purpose. For an uncertain edge setpoint -> sensor, the engine:

  1. designs a randomised step test: X alternates between low and high values
     in blocks (random order, balanced), around a SAFE operating point;
  2. checks with the twin that trip risk stays acceptable at both settings;
  3. runs it on the plant (here: the plant simulator stands in for the real line);
  4. compares Y between high and low blocks, adjusting for slow drift in the plant
     (regression on level + time trend). Because the order was random, nothing
     else can explain a difference: it is causal;
  5. checks whether an effect is already explained by a known path
     (e.g. speed setpoint -> speed -> pressure), so no redundant direct edge is added.

Rare outcomes (trips) cannot be tested in a few hours; we test the mechanism
(setpoint -> physical sensor) instead.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import t as t_dist

from .discovery import CausalGraph
from .scm import CausalTwin
from .simulator import CONTROL_BOUNDS, CONTROLS, UNITS, VARIABLES, Params, step


@dataclass
class ExperimentPlan:
    source: str
    target: str
    base_setpoints: dict
    low: float
    high: float
    block_min: int
    order: list            # e.g. ["high", "low", ...]
    risk_low: float
    risk_high: float
    reason: str
    predicted_diff: float = 0.0   # twin's prediction using only trusted edges
    edge_in_twin: bool = False    # is source -> target already a trusted edge of the twin?

    @property
    def duration_min(self):
        return self.block_min * len(self.order)

    def as_dict(self):
        d = self.__dict__.copy()
        d["duration_min"] = self.duration_min
        return d


@dataclass
class ExperimentResult:
    plan: ExperimentPlan
    effect_per_unit: float
    diff: float
    p_value: float
    min_detectable: float
    verdict: str           # "confirmed" | "rejected"
    data: pd.DataFrame

    def as_dict(self):
        return {"source": self.plan.source, "target": self.plan.target,
                "test": f"{self.plan.source} {self.plan.low:g} vs {self.plan.high:g} {UNITS[self.plan.source]}, "
                        f"{len(self.plan.order)} blocks x {self.plan.block_min} min",
                "difference_high_minus_low": round(self.diff, 3), "unit": UNITS[self.plan.target],
                "effect_per_unit": round(self.effect_per_unit, 4), "p_value": float(f"{self.p_value:.3g}"),
                "twin_predicted_difference_via_known_paths": round(self.plan.predicted_diff, 3),
                "smallest_detectable_difference": round(self.min_detectable, 3), "verdict": self.verdict}


def uncertain_edges(graph: CausalGraph, min_conf: float = 0.5) -> list[tuple[str, str]]:
    """Edges from a setpoint that discovery could not settle (low stability)."""
    return [(e.source, e.target) for e in graph.edges if e.source in CONTROLS and e.confidence < min_conf]


def design(twin: CausalTwin, history: pd.DataFrame, source: str, target: str, base_setpoints: dict | None = None,
           amplitudes=(0.25, 0.18, 0.12, 0.08), n_blocks: int = 12, block_min: int = 40, max_risk: float = 0.35,
           seed: int = 0) -> ExperimentPlan:
    """Biggest step (fraction of the setpoint's range) that the twin says is safe."""
    lo_b, hi_b = CONTROL_BOUNDS[source]
    base = {c: float(history[c].iloc[-1]) for c in CONTROLS}
    base.update(base_setpoints or {})
    centre = base[source]
    rng = np.random.default_rng(seed)
    order = list(rng.permutation(["low", "high"] * (n_blocks // 2)))
    in_twin = any(s_ == source for s_, _ in twin.parents.get(target, []))
    for amp in amplitudes:
        half = amp * (hi_b - lo_b) / 2
        low, high = max(lo_b, centre - half), min(hi_b, centre + half)
        sims = {lvl: twin.what_if(history, {**base, source: v}, horizon=60, n_paths=150)
                for lvl, v in (("low", low), ("high", high))}
        risk = {lvl: r.hi for lvl, r in sims.items()}
        if max(risk.values()) <= max_risk:
            break
    predicted = float(np.mean(sims["high"].paths[target][-20:]) - np.mean(sims["low"].paths[target][-20:]))
    ok = max(risk.values()) <= max_risk
    reason = (f"step of +/-{half:.1f} {UNITS[source]} around {centre:g}; twin's upper-90% trip risk stays "
              f"{100 * max(risk.values()):.0f}% (limit {100 * max_risk:.0f}%)"
              if ok else f"UNSAFE: even the smallest step gives upper-90% trip risk {100 * max(risk.values()):.0f}%")
    return ExperimentPlan(source, target, base, round(low, 2), round(high, 2), block_min, order,
                          risk["low"], risk["high"], reason, predicted, in_twin)


def run_on_plant(plan: ExperimentPlan, plant_state: pd.Series, params: Params | None = None,
                 seed: int = 1, settle_min: int = 30) -> pd.DataFrame:
    """Execute the step test on the plant. The simulator stands in for the real line."""
    p = params or Params()
    rng = np.random.default_rng(seed)
    state = {k: np.array([float(plant_state[k])]) for k in VARIABLES}
    for c, v in plan.base_setpoints.items():
        state[c] = np.array([v])
    schedule = ["base"] * settle_min + [lvl for lvl in plan.order for _ in range(plan.block_min)]
    rows, t0 = [], 0
    for t, lvl in enumerate(schedule):
        if lvl != "base":
            state[plan.source] = np.array([plan.low if lvl == "low" else plan.high])
        new = step(state, t0 + t + 1, p, rng, 1)
        rows.append({**{k: float(v[0]) for k, v in new.items() if k in VARIABLES}, "level": lvl,
                     "block": -1 if lvl == "base" else (t - settle_min) // plan.block_min})
        for c in CONTROLS:
            new[c] = state[c]
        state = new
    return pd.DataFrame(rows)


def analyse(plan: ExperimentPlan, data: pd.DataFrame, alpha: float = 0.01, skip_min: int = 25) -> ExperimentResult:
    """Block means of the target (each block's first minutes skipped to settle),
    regressed on [high?, time trend]. The 'high?' coefficient is the causal effect."""
    d = data[data["block"] >= 0].copy()
    d["minute_in_block"] = d.groupby("block").cumcount()
    d = d[d["minute_in_block"] >= skip_min]
    means = d.groupby("block").agg(level=("level", "first"), y=(plan.target, "mean")).reset_index()
    X = np.column_stack([np.ones(len(means)), (means["level"] == "high").to_numpy(float),
                         means["block"].to_numpy(float)])
    y = means["y"].to_numpy()
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    dof = len(y) - X.shape[1]
    cov = (resid @ resid / dof) * np.linalg.inv(X.T @ X)
    diff, se = float(beta[1]), float(np.sqrt(cov[1, 1]))
    p = float(2 * t_dist.sf(abs(diff / se), dof)) if se > 0 else 0.0
    matches = abs(diff - plan.predicted_diff) <= max(2.5 * se, 0.25 * abs(diff)) and abs(plan.predicted_diff) > 0
    if p >= alpha:
        verdict = "rejected"
    elif plan.edge_in_twin:
        verdict = "confirmed" + (" (twin's prediction matches)" if matches else " (twin's size is off)")
    elif matches:
        verdict = "explained by known path"   # real effect, but no direct edge needed
    else:
        verdict = "confirmed (new direct edge)"
    return ExperimentResult(plan, diff / (plan.high - plan.low), diff, p, 2.8 * se, verdict, data)


def apply_results(graph: CausalGraph, results: list[ExperimentResult]) -> None:
    """Experiments overrule passive evidence: confirmed -> confidence 1; rejected or
    explained by a known path -> confidence 0 (the direct edge is not used)."""
    verdicts = {(r.plan.source, r.plan.target): r.verdict for r in results}
    for e in graph.edges:
        v = verdicts.get((e.source, e.target))
        if v:
            e.confidence = 1.0 if v.startswith("confirmed") else 0.0
            e.verified = v
