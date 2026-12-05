"""The "normal ML" baseline we compare against.

A strong predictive model (gradient boosting) trained to predict a trip in the
next hour from the current readings. This is what most predictive-maintenance
tools do. Two things it gets wrong, which the demo measures:
  1. Its "risk drivers" (feature importance) rank correlated symptoms such as
     bearing temperature as important, though they are not causes.
  2. Its "what-if" (change one input, re-predict) holds every other reading
     fixed, so it cannot see effects that travel through other variables
     (valve -> pressure -> trip), and it promises gains from symptoms.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance

from .simulator import TARGET


def future_trip(df: pd.DataFrame, horizon: int = 60) -> pd.Series:
    f = df[TARGET][::-1].rolling(horizon, min_periods=1).max()[::-1].shift(-1)
    return f.fillna(0.0)


class NaivePredictor:
    def __init__(self, horizon: int = 60, seed: int = 0):
        self.horizon = horizon
        self.seed = seed
        self.features: list[str] = []

    def fit(self, df: pd.DataFrame) -> "NaivePredictor":
        self.features = [c for c in df.columns if c != TARGET]
        y = future_trip(df, self.horizon)
        n = int(len(df) * 0.8)
        X = df[self.features]
        self.model = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05,
                                                    random_state=self.seed).fit(X.iloc[:n], y.iloc[:n])
        imp = permutation_importance(self.model, X.iloc[n:], y.iloc[n:], scoring="roc_auc",
                                     n_repeats=5, random_state=self.seed)
        self.importance = (pd.Series(imp.importances_mean, index=self.features)
                           .sort_values(ascending=False))
        self.auc = float(_auc(y.iloc[n:].to_numpy(), self.model.predict_proba(X.iloc[n:])[:, 1]))
        return self

    def risk(self, row: pd.Series, changes: dict | None = None) -> float:
        x = row[self.features].copy()
        for k, v in (changes or {}).items():
            x[k] = v
        return float(self.model.predict_proba(x.to_frame().T)[:, 1][0])


def _auc(y, p):
    order = np.argsort(p)
    y = y[order]
    n1 = y.sum()
    n0 = len(y) - n1
    ranks = np.arange(1, len(y) + 1)
    return (ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n0 * n1) if n0 and n1 else float("nan")
