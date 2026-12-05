"""Ground-truth pump line ("the real plant").

This module is the *truth*. The causal engine never reads its equations; it only
sees the raw CSV exports. We use the truth only to (a) generate data and
(b) score the engine: graph accuracy, what-if accuracy and whether a
recommended fix really prevents failure.

Time step = 1 minute. Every causal effect acts with a lag of 1 step.

True causal story (the "decoy" trap is built in):
    speed_sp -> speed -> pressure -> failure
    valve ----------------^   pressure -> vibration -> failure
    speed -> vibration
    load -> current, load -> pressure
    speed -> current -> bearing_temp      (temp is a SYMPTOM of speed/load)
    ambient -> bearing_temp, coolant -> bearing_temp
Bearing temperature rises before failures (both are driven by speed and load)
but it does NOT cause failure. Cooling the bearing therefore changes nothing.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

CONTROLS = ["speed_sp", "valve", "coolant"]          # operator setpoints
EXOGENOUS = ["load", "ambient"]                      # outside the operator's control
SENSORS = ["speed", "current", "pressure", "vibration", "bearing_temp"]
TARGET = "failure"
VARIABLES = CONTROLS + EXOGENOUS + SENSORS + [TARGET]

CONTROL_BOUNDS = {"speed_sp": (55.0, 100.0), "valve": (25.0, 95.0), "coolant": (15.0, 90.0)}
UNITS = {
    "speed_sp": "% rated", "valve": "% open", "coolant": "L/min", "load": "%",
    "ambient": "°C", "speed": "% rated", "current": "A", "pressure": "bar",
    "vibration": "mm/s", "bearing_temp": "°C", "failure": "trip",
}

# True cause -> effect edges (summary graph, self-loops excluded).
TRUE_EDGES = {
    ("speed_sp", "speed"),
    ("load", "current"), ("speed", "current"),
    ("speed", "pressure"), ("valve", "pressure"), ("load", "pressure"),
    ("speed", "vibration"), ("pressure", "vibration"),
    ("current", "bearing_temp"), ("ambient", "bearing_temp"), ("coolant", "bearing_temp"),
    ("pressure", "failure"), ("vibration", "failure"),
}
# After seal wear the lubricant film becomes temperature-sensitive:
# the bearing temperature turns from a symptom into a REAL cause of trips.
TRUE_EDGES_AFTER_WEAR = TRUE_EDGES | {("bearing_temp", "failure")}


@dataclass
class Params:
    p_ref: float = 92.0       # pressure where hazard is at baseline
    v_ref: float = 6.0        # vibration where hazard is at baseline
    logit0: float = -6.4      # baseline per-minute trip log-odds
    b_p: float = 0.085        # log-odds per bar above p_ref
    b_v: float = 0.9          # log-odds per mm/s above v_ref
    wear_at: int | None = None  # minute when seal wear starts (None = healthy plant)
    b_t: float = 0.10         # after wear: log-odds per degC above t_ref
    t_ref: float = 62.0       # a worn seal raises trip odds above ~60 degC: more trips overall, worst when hot
    noise: dict = field(default_factory=lambda: {
        "load": 1.2, "ambient": 0.25, "speed": 0.5, "current": 1.0,
        "pressure": 1.2, "vibration": 0.15, "bearing_temp": 0.3,
    })


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def step(prev: dict, t: int | np.ndarray, p: Params, rng: np.random.Generator, n: int) -> dict:
    """One minute of plant physics. `prev` holds arrays (n,) at time t-1.

    Controls in the returned dict are copied from `prev` (the caller sets them).
    """
    e = {k: rng.standard_normal(n) * s for k, s in p.noise.items()}
    out = {}
    out["load"] = 0.97 * prev["load"] + 0.03 * 60.0 + e["load"]
    out["ambient"] = (0.95 * prev["ambient"]
                      + 0.05 * (25.0 + 5.0 * np.sin(2 * np.pi * (t - 1) / 1440.0)) + e["ambient"])
    out["speed"] = 0.6 * prev["speed"] + 0.4 * prev["speed_sp"] + e["speed"]
    out["current"] = 0.2 * prev["load"] + 0.6 * prev["speed"] + e["current"]
    p_eq = 0.0112 * prev["speed"] ** 2 - 0.6 * prev["valve"] + 0.2 * prev["load"] + 40.0  # pump affinity law
    out["pressure"] = 0.5 * prev["pressure"] + 0.5 * p_eq + e["pressure"]
    v_eq = 0.05 * prev["speed"] + 0.02 * prev["pressure"]
    out["vibration"] = 0.4 * prev["vibration"] + 0.6 * v_eq + e["vibration"]
    t_eq = 1.0 * prev["current"] + 0.3 * prev["ambient"] - 0.15 * prev["coolant"] + 7.0
    out["bearing_temp"] = 0.9 * prev["bearing_temp"] + 0.1 * t_eq + e["bearing_temp"]
    logit = p.logit0 + p.b_p * (prev["pressure"] - p.p_ref) + p.b_v * (prev["vibration"] - p.v_ref)
    if p.wear_at is not None:
        logit = logit + np.where(np.asarray(t) >= p.wear_at, p.b_t * (prev["bearing_temp"] - p.t_ref), 0.0)
    out["hazard"] = _sigmoid(logit)
    out["failure"] = (rng.random(n) < out["hazard"]).astype(float)
    for c in CONTROLS:
        out[c] = prev[c]
    return out


def _initial_state(n: int) -> dict:
    return {"speed_sp": np.full(n, 80.0), "valve": np.full(n, 60.0), "coolant": np.full(n, 50.0),
            "load": np.full(n, 60.0), "ambient": np.full(n, 25.0), "speed": np.full(n, 80.0),
            "current": np.full(n, 58.0), "pressure": np.full(n, 88.0), "vibration": np.full(n, 6.0),
            "bearing_temp": np.full(n, 60.0), "failure": np.zeros(n), "hazard": np.zeros(n)}


def random_schedule(n_steps: int, rng: np.random.Generator, mean_hold: float = 120.0) -> pd.DataFrame:
    """Operators change setpoints at random times (piecewise-constant)."""
    sched = np.empty((n_steps, len(CONTROLS)))
    for j, c in enumerate(CONTROLS):
        lo, hi = CONTROL_BOUNDS[c]
        t = 0
        while t < n_steps:
            hold = max(10, int(rng.exponential(mean_hold)))
            sched[t:t + hold, j] = rng.uniform(lo + 5, hi - 5)
            t += hold
    return pd.DataFrame(sched, columns=CONTROLS)


# The operating point at the end of the history: high speed + throttled valve.
# This is the "heading for failure" situation the demo starts from.
RISKY_SETPOINTS = {"speed_sp": 90.0, "valve": 50.0, "coolant": 35.0}


def simulate(n_steps: int = 30000, seed: int = 0, params: Params | None = None,
             final_setpoints: dict | None = RISKY_SETPOINTS, final_len: int = 90) -> pd.DataFrame:
    """Simulate the plant. Returns one row per minute (truth, no missing data)."""
    p = params or Params()
    rng = np.random.default_rng(seed)
    sched = random_schedule(n_steps, rng)
    if final_setpoints:
        for c, v in final_setpoints.items():
            sched.loc[n_steps - final_len:, c] = v
    state = _initial_state(1)
    rows = []
    for t in range(n_steps):
        for c in CONTROLS:
            state[c] = np.array([sched.at[t, c]])
        new = step(state, t + 1, p, rng, 1)
        rows.append({k: float(v[0]) for k, v in state.items()})
        state = new
    df = pd.DataFrame(rows)
    df.index = pd.date_range("2026-11-01", periods=n_steps, freq="1min", name="timestamp")
    return df[VARIABLES + ["hazard"]]


def true_risk(history: pd.DataFrame, interventions: dict | None = None, horizon: int = 60,
              n_paths: int = 2000, seed: int = 123, params: Params | None = None) -> float:
    """TRUE probability of >=1 trip within `horizon` minutes if `interventions`
    (absolute setpoint values) are applied now and held. Uses the real equations."""
    p = params or Params()
    rng = np.random.default_rng(seed)
    last = history.iloc[-1]
    state = {k: np.full(n_paths, float(last[k])) for k in VARIABLES}
    for c, v in (interventions or {}).items():
        state[c] = np.full(n_paths, float(v))
    t0 = len(history)
    survive = np.ones(n_paths)
    for h in range(horizon):
        new = step(state, t0 + h, p, rng, n_paths)
        survive *= 1.0 - new["hazard"]
        for c in CONTROLS:
            new[c] = state[c]
        state = new
    return float(1.0 - survive.mean())


def export_raw(df: pd.DataFrame, sensors_path, events_path, seed: int = 0) -> None:
    """Write the plant data the way a real site delivers it (heterogeneous):

    * sensors.csv - 1-min SCADA sensor readings with ~1% dropped rows and a few NaNs;
      ambient temperature comes from a weather feed only every 5 minutes.
    * events.csv  - event log: setpoint changes (operator actions) and TRIP events.
    """
    rng = np.random.default_rng(seed + 999)
    sens = df[["load", "ambient", "speed", "current", "pressure", "vibration", "bearing_temp"]].copy()
    sens.loc[sens.index.minute % 5 != 0, "ambient"] = np.nan
    for c in ["current", "pressure", "vibration", "bearing_temp"]:
        sens.loc[rng.random(len(sens)) < 0.003, c] = np.nan
    keep = rng.random(len(sens)) > 0.01
    keep[-120:] = True  # keep the latest window intact so "now" is well-defined
    sens = sens[keep].round(4)
    sens.to_csv(sensors_path)

    ev = []
    for c in CONTROLS:
        changes = df[c].ne(df[c].shift())
        for ts, v in df.loc[changes, c].items():
            ev.append((ts, "SETPOINT_CHANGE", c, round(float(v), 3)))
    for ts in df.index[df["failure"] > 0]:
        ev.append((ts, "TRIP", "seal", 1.0))
    events = pd.DataFrame(ev, columns=["timestamp", "event_type", "tag", "value"]).sort_values("timestamp")
    events.to_csv(events_path, index=False)
