"""Fitted structural causal model (the "twin") + what-if engine.

For every variable we learn an equation from ONLY its discovered causes
(its parents in the causal graph). A what-if is then a do()-intervention:
we overwrite a setpoint and roll the equations forward in time.

Uncertainty has two parts and we report both:
  * process noise   -> Monte Carlo paths (each equation's leftover noise)
  * model uncertainty -> an ensemble of models fitted on bootstrap resamples
The answer is a failure probability with a 90% interval across the ensemble.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from .discovery import CausalGraph
from .simulator import CONTROLS, TARGET


def _features(cols: list[np.ndarray], squares: bool) -> np.ndarray:
    X = np.column_stack(cols)
    return np.column_stack([X, X ** 2]) if squares else X


@dataclass
class NodeModel:
    parents: list            # [(var, lag), ...]
    mean: np.ndarray
    sd: np.ndarray
    coef: np.ndarray
    intercept: float
    resid_sd: float = 0.0
    logistic: bool = False


@dataclass
class RiskEstimate:
    mean: float
    lo: float               # 5th percentile across ensemble
    hi: float               # 95th percentile across ensemble
    members: np.ndarray
    paths: dict             # variable -> mean trajectory over the horizon

    def as_dict(self):
        return {"risk": round(self.mean, 4), "risk_low_90": round(self.lo, 4),
                "risk_high_90": round(self.hi, 4)}


class CausalTwin:
    def __init__(self, graph: CausalGraph, min_conf: float = 0.5, n_members: int = 8,
                 block: int = 500, seed: int = 0):
        self.graph = graph
        self.min_conf = min_conf
        self.n_members = n_members
        self.block = block
        self.seed = seed
        trusted = graph.summary_edges(min_conf)
        self.parents = {
            v: [(s, lag) for s, lag in graph.parents.get(v, []) if s == v or (s, v) in trusted]
            for v in graph.variables if v not in CONTROLS
        }
        self.tau = graph.tau_max
        self.members: list[dict] = []

    # ---------------------------------------------------------------- fit
    def _design(self, df: pd.DataFrame, node: str):
        cols = [df[s].shift(lag).to_numpy() for s, lag in self.parents[node]]
        return cols, df[node].to_numpy()

    def fit(self, df: pd.DataFrame) -> "CausalTwin":
        rng = np.random.default_rng(self.seed)
        n = len(df)
        start = self.tau
        designs = {v: self._design(df, v) for v in self.parents}
        n_blocks = int(np.ceil((n - start) / self.block))
        self.members = []
        for k in range(self.n_members):
            if k == 0:
                idx = np.arange(start, n)                       # member 0 = all data
            else:
                b = rng.integers(0, n_blocks, n_blocks)          # block bootstrap (keeps time structure)
                idx = np.concatenate([np.arange(start + i * self.block,
                                                min(n, start + (i + 1) * self.block)) for i in b])
            self.members.append({v: self._fit_node(v, designs[v], idx) for v in self.parents})
        return self

    def _fit_node(self, node: str, design, idx) -> NodeModel:
        cols, y = design
        is_event = node == TARGET
        if not cols:   # no causes found: constant + noise
            yy = y[idx]
            return NodeModel([], np.zeros(0), np.ones(0), np.zeros(0), float(np.mean(yy)),
                             float(np.std(yy)), is_event)
        X = _features([c[idx] for c in cols], squares=not is_event)
        yy = y[idx]
        mean, sd = X.mean(0), X.std(0) + 1e-9
        Z = (X - mean) / sd
        if is_event:
            m = LogisticRegression(C=np.inf, max_iter=5000, tol=1e-10).fit(Z, yy)
            return NodeModel(self.parents[node], mean, sd, m.coef_[0], float(m.intercept_[0]), 0.0, True)
        A = np.column_stack([np.ones(len(Z)), Z])
        beta, *_ = np.linalg.lstsq(A, yy, rcond=None)
        resid = yy - A @ beta
        return NodeModel(self.parents[node], mean, sd, beta[1:], float(beta[0]), float(np.std(resid)))

    # ------------------------------------------------------------ what-if
    def what_if(self, history: pd.DataFrame, interventions: dict | None = None, horizon: int = 60,
                n_paths: int = 400, seed: int = 7) -> RiskEstimate:
        """P(>=1 trip within `horizon` min) if `interventions` (absolute setpoint
        values, held from now on) are applied. do(X = x) on the twin."""
        last = history.iloc[-self.tau:]
        risks, paths_sum = [], {}
        for model in self.members:
            rng = np.random.default_rng(seed)   # common random numbers -> fair comparisons
            buf = {v: np.tile(last[v].to_numpy(dtype=float), (n_paths, 1)) for v in history.columns}
            for c, val in (interventions or {}).items():
                buf[c][:, -1] = float(val)
            survive = np.ones(n_paths)
            traj = {v: [] for v in history.columns}
            for _ in range(horizon):
                new = {}
                for v, nm in model.items():
                    if not nm.parents:
                        new[v] = np.full(n_paths, nm.intercept) + rng.standard_normal(n_paths) * nm.resid_sd
                        continue
                    X = _features([buf[s][:, -lag] for s, lag in nm.parents], squares=not nm.logistic)
                    z = ((X - nm.mean) / nm.sd) @ nm.coef + nm.intercept
                    if nm.logistic:
                        p = 1.0 / (1.0 + np.exp(-z))
                        survive *= 1.0 - p
                        new[v] = p
                    else:
                        new[v] = z + rng.standard_normal(n_paths) * nm.resid_sd
                for c in CONTROLS:
                    new[c] = buf[c][:, -1]
                for v in buf:
                    buf[v] = np.column_stack([buf[v][:, 1:], new[v]])
                    traj[v].append(float(new[v].mean()))
            risks.append(1.0 - survive.mean())
            for v, t in traj.items():
                paths_sum[v] = paths_sum.get(v, 0) + np.array(t)
        r = np.array(risks)
        paths = {v: s / len(self.members) for v, s in paths_sum.items()}
        return RiskEstimate(float(r.mean()), float(np.percentile(r, 5)), float(np.percentile(r, 95)), r, paths)
