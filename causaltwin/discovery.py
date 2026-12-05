"""Causal discovery on time-series with PCMCI (tigramite).

Why PCMCI: it tests "does X(t-lag) still predict Y(t) after removing everything
else that could explain it (Y's own past and other candidate causes)?" That is
how it drops correlated-but-not-causal sensors like bearing temperature.

We add two pieces of plant knowledge, both stated openly:
  1. setpoints (controls) are set by operators, so nothing in the plant causes them;
  2. a trip is the end event: it does not cause the sensors.

Edge confidence = how often an edge is found when we re-run discovery on
separate time chunks of the data (stability), shown next to its p-value.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.stats import chi2
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from tigramite import data_processing as pp
from tigramite.independence_tests.parcorr import ParCorr
from tigramite.pcmci import PCMCI

from .simulator import CONTROLS, TARGET


@dataclass
class Edge:
    source: str
    target: str
    lags: list[int]
    strength: float          # partial correlation at the best lag (signed)
    p_value: float
    confidence: float = 1.0  # stability across data chunks (0..1)
    verified: str | None = None  # "confirmed" / "rejected" by an intervention experiment

    def as_dict(self):
        return self.__dict__.copy()


@dataclass
class CausalGraph:
    variables: list[str]
    edges: list[Edge]
    parents: dict = field(default_factory=dict)   # target -> [(source, lag), ...] incl. self-lags
    tau_max: int = 2

    def summary_edges(self, min_conf: float = 0.0) -> set[tuple[str, str]]:
        return {(e.source, e.target) for e in self.edges if e.confidence >= min_conf}

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame([e.as_dict() for e in self.edges])


def _link_assumptions(variables: list[str], tau_max: int) -> dict:
    """Allowed links j -> i. '-?>' = 'may be a lagged cause' (tested by PCMCI)."""
    la = {}
    for i, vi in enumerate(variables):
        la[i] = {}
        if vi in CONTROLS:
            continue  # operator setpoints have no plant causes
        for j, vj in enumerate(variables):
            if vj == TARGET and vi != TARGET:
                continue  # the trip event does not drive sensors
            if vi == TARGET and vj == TARGET:
                continue  # trips are rare, independent events
            for lag in range(1, tau_max + 1):
                la[i][(j, -lag)] = "-?>"
    return la


def _run_pcmci(data: np.ndarray, variables: list[str], tau_max: int, alpha: float):
    frame = pp.DataFrame(data, var_names=variables)
    pcmci = PCMCI(frame, ParCorr(significance="analytic"), verbosity=0)
    res = pcmci.run_pcmci(tau_min=1, tau_max=tau_max, pc_alpha=0.05, alpha_level=alpha,
                          link_assumptions=_link_assumptions(variables, tau_max))
    return res


def _edges_from_result(res, variables: list[str], tau_max: int) -> tuple[list[Edge], dict]:
    graph, val, pv = res["graph"], res["val_matrix"], res["p_matrix"]
    n = len(variables)
    edges, parents = [], {v: [] for v in variables}
    for j in range(n):          # source
        for i in range(n):      # target
            lags = [lag for lag in range(1, tau_max + 1) if graph[j, i, lag] == "-->"]
            for lag in lags:
                parents[variables[i]].append((variables[j], lag))
            if lags and i != j:
                best = max(lags, key=lambda l: abs(val[j, i, l]))
                edges.append(Edge(variables[j], variables[i], lags,
                                  float(val[j, i, best]), float(pv[j, i, best])))
    return edges, parents


def _lagged(df: pd.DataFrame, cols: list[str], tau_max: int) -> pd.DataFrame:
    return pd.concat({(c, lag): df[c].shift(lag) for c in cols for lag in range(1, tau_max + 1)}, axis=1)


def _logit(X: np.ndarray, y: np.ndarray) -> LogisticRegression:
    return LogisticRegression(C=np.inf, max_iter=5000, tol=1e-10).fit(X, y)


def _loglik(X: np.ndarray, y: np.ndarray) -> float:
    m = _logit(X, y)
    p = np.clip(m.predict_proba(X)[:, 1], 1e-12, 1 - 1e-12)
    return float(np.sum(y * np.log(p) + (1 - y) * np.log(1 - p)))


def event_parents(df: pd.DataFrame, target: str, tau_max: int = 1, alpha: float = 0.01) -> list[Edge]:
    """Causes of a rare yes/no event (a trip).

    Partial correlation is weak for rare binary events, so we use a conditional
    independence test built for them: a logistic-regression likelihood-ratio test.
    For each candidate X: does adding X's past improve prediction of the trip,
    given the past of the other candidates? (Granger-style, with backward elimination.)

    Plant knowledge: a setpoint is a number in the control system; it cannot break
    a seal by itself. Only physical quantities can, so candidates are the measured
    physical variables. Setpoints still reach the trip *through* them (indirect effect).
    """
    cands = [c for c in df.columns if c != target and c not in CONTROLS]
    lagged = _lagged(df, cands, tau_max)
    ok = lagged.notna().all(axis=1)
    X = StandardScaler().fit_transform(lagged[ok].to_numpy())
    y = df.loc[ok, target].to_numpy()
    if y.sum() < 5:
        return []
    cols = list(lagged.columns)

    def colidx(vars_):
        return [k for k, col in enumerate(cols) if col[0] in vars_]

    # Backward elimination: overlapping sensors (speed, current, temperature...)
    # hide each other's effect, so repeatedly drop the least significant
    # candidate and re-test the rest, until every survivor is significant.
    current = list(cands)
    while current:
        full = _loglik(X[:, colidx(current)], y)
        pvals = {}
        for c in current:
            rest = [v for v in current if v != c]
            ll = _loglik(X[:, colidx(rest)], y) if rest else _loglik(np.zeros((len(y), 1)), y)
            pvals[c] = float(chi2.sf(max(2.0 * (full - ll), 0.0), df=tau_max))
        worst = max(pvals, key=pvals.get)
        if pvals[worst] <= alpha:
            break
        current.remove(worst)
    if not current:
        return []
    coef = _logit(X[:, colidx(current)], y).coef_[0]
    sub = [cols[k] for k in colidx(current)]
    edges = []
    for c in current:
        idx = [k for k, col in enumerate(sub) if col[0] == c]
        best = max(idx, key=lambda k: abs(coef[k]))
        edges.append(Edge(c, target, list(range(1, tau_max + 1)), float(coef[best]), pvals[c]))
    return edges


def discover(df: pd.DataFrame, tau_max: int = 2, alpha: float = 0.001, event_alpha: float = 0.01,
             n_chunks: int = 4) -> CausalGraph:
    """Find the causal graph. Continuous sensors: PCMCI (partial correlation).
    Trip events: logistic likelihood-ratio test. Then a stability check per edge."""
    variables = list(df.columns)
    cont = [v for v in variables if v != TARGET]

    def run(frame: pd.DataFrame, a_pcmci: float, a_event: float):
        res = _run_pcmci(frame[cont].to_numpy(dtype=float), cont, tau_max, a_pcmci)
        edges, parents = _edges_from_result(res, cont, tau_max)
        ev = event_parents(frame, TARGET, 1, a_event) if TARGET in frame else []
        parents[TARGET] = [(e.source, lag) for e in ev for lag in e.lags]
        return edges + ev, parents

    edges, parents = run(df, alpha, event_alpha)

    # Stability: re-run on separate time chunks (looser alpha: each chunk has less data).
    if n_chunks > 1:
        counts: dict = {}
        for chunk in np.array_split(np.arange(len(df)), n_chunks):
            for e in run(df.iloc[chunk], 0.01, 0.05)[0]:
                counts[(e.source, e.target)] = counts.get((e.source, e.target), 0) + 1
        for e in edges:
            e.confidence = counts.get((e.source, e.target), 0) / n_chunks
    return CausalGraph(variables, edges, parents, tau_max)


def score_graph(found: set, truth: set) -> dict:
    tp = len(found & truth)
    fp = len(found - truth)
    fn = len(truth - found)
    prec = tp / (tp + fp) if tp + fp else 1.0
    rec = tp / (tp + fn) if tp + fn else 1.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {"precision": prec, "recall": rec, "f1": f1, "shd": fp + fn, "tp": tp, "fp": fp, "fn": fn,
            "missing": sorted(truth - found), "extra": sorted(found - truth)}
