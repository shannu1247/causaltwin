"""Ingest heterogeneous plant data into one clean, regular time-series table.

Inputs (as a real site delivers them):
  * sensors.csv : SCADA readings, 1-min nominal, with dropped rows and NaNs;
                  ambient temperature only every 5 min (weather feed).
  * events.csv  : event log with SETPOINT_CHANGE (operator actions) and TRIP events.

Output: a 1-min DataFrame with every variable, plus a data-quality report.
"""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from .simulator import CONTROLS, VARIABLES

SENSOR_COLS = ["load", "ambient", "speed", "current", "pressure", "vibration", "bearing_temp"]


@dataclass
class QualityReport:
    rows_expected: int
    rows_received: int
    values_imputed: dict
    setpoint_changes: int
    trips: int

    def as_dict(self):
        return self.__dict__.copy()


def load_plant_data(sensors_path, events_path, max_gap: int = 10) -> tuple[pd.DataFrame, QualityReport]:
    sens = pd.read_csv(sensors_path, parse_dates=["timestamp"], index_col="timestamp")
    events = pd.read_csv(events_path, parse_dates=["timestamp"])

    start = min(sens.index.min(), events["timestamp"].min()).floor("min")
    end = sens.index.max().floor("min")
    grid = pd.date_range(start, end, freq="1min", name="timestamp")

    sens = sens[~sens.index.duplicated()].reindex(grid)
    imputed = {}
    for c in SENSOR_COLS:
        missing = int(sens[c].isna().sum())
        # slow weather feed and short dropouts: time interpolation, then edge fill
        sens[c] = sens[c].interpolate("time", limit=max_gap if c != "ambient" else None).ffill().bfill()
        imputed[c] = missing

    # Setpoints come from the event log -> step functions (forward fill).
    sp = events[events["event_type"] == "SETPOINT_CHANGE"]
    ctrl = pd.DataFrame(index=grid)
    for c in CONTROLS:
        s = sp[sp["tag"] == c].set_index("timestamp")["value"]
        s = s[~s.index.duplicated(keep="last")]
        ctrl[c] = s.reindex(grid).ffill().bfill()

    trips = events[events["event_type"] == "TRIP"]["timestamp"].dt.floor("min")
    fail = pd.Series(0.0, index=grid)
    fail[fail.index.isin(trips)] = 1.0

    df = pd.concat([ctrl, sens], axis=1)
    df["failure"] = fail
    report = QualityReport(
        rows_expected=len(grid),
        rows_received=int(len(pd.read_csv(sensors_path, usecols=[0]))),
        values_imputed=imputed,
        setpoint_changes=int(len(sp)),
        trips=int(fail.sum()),
    )
    return df[VARIABLES], report
