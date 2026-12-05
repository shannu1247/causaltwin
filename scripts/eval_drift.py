"""Score the dynamic-graph pipeline on plants it was NOT tuned on (seeds 21-26).

Usage:  python scripts/eval_drift.py
Writes results/drift_eval.json and results/drift_eval.md
"""
import json
import sys
import warnings
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

from causaltwin.discovery import discover  # noqa: E402
from causaltwin.dynamic import run_dynamic, updated_twin  # noqa: E402
from causaltwin.scm import CausalTwin  # noqa: E402
from causaltwin.simulator import Params, simulate, true_risk  # noqa: E402

W, WEAR = 7 * 1440, 18000
SETPOINTS = {"speed_sp": 84.0, "valve": 55.0, "coolant": 35.0}
TRUE_TRIP_CAUSES = {"pressure", "vibration", "bearing_temp"}

rows = []
for seed in range(21, 27):
    P = Params(wear_at=WEAR)
    df = simulate(30000, seed=seed, params=P, final_setpoints=SETPOINTS)
    obs = df.drop(columns="hazard")
    old = CausalTwin(discover(obs.iloc[:W], n_chunks=4)).fit(obs.iloc[:W])
    res = run_dynamic(obs, old, W)
    new = updated_twin(old, obs, res)
    h = lambda t: None if t is None else (obs.index.get_loc(t) - WEAR) / 60  # noqa: E731
    tr = true_risk(df, params=P)
    r = {"seed": seed, "alarm_h": h(res.alarm_time), "change_point_err_h": h(res.change_point),
         "false_alarm": res.alarm_time is not None and h(res.alarm_time) < 0,
         "added": [s for s, _ in res.new_edges],
         "temp_found": ("bearing_temp", "failure") in res.new_edges,
         "temp_found_h": None, "false_edges": [s for s, _ in res.new_edges if s not in TRUE_TRIP_CAUSES],
         "true_risk": tr, "old_risk": old.what_if(obs).mean, "new_risk": new.what_if(obs).mean}
    for v in res.versions:
        if "bearing_temp" in v["trip_causes"] and r["temp_found_h"] is None and v["label"] != "v1 commissioning graph":
            r["temp_found_h"] = h(obs.index[obs.index.get_indexer([v["time"]])[0]])
    rows.append(r)
    print(r, flush=True)

f = [r for r in rows if r["temp_found_h"] is not None]
s = {"plants": len(rows), "false_alarms": sum(r["false_alarm"] for r in rows),
     "alarm_h_median": float(np.median([r["alarm_h"] for r in rows if r["alarm_h"] is not None])),
     "change_point_abs_err_h_median": float(np.median([abs(r["change_point_err_h"]) for r in rows
                                                       if r["change_point_err_h"] is not None])),
     "new_cause_found": len(f), "new_cause_h_median": float(np.median([r["temp_found_h"] for r in f])) if f else None,
     "false_edges": sum(len(r["false_edges"]) for r in rows),
     "risk_err_old_pts": float(np.mean([abs(r["old_risk"] - r["true_risk"]) for r in rows]) * 100),
     "risk_err_new_pts": float(np.mean([abs(r["new_risk"] - r["true_risk"]) for r in rows]) * 100)}
(ROOT / "results" / "drift_eval.json").write_text(json.dumps({"summary": s, "per_plant": rows}, indent=2, default=float))
md = f"""# Dynamic graph on {s['plants']} unseen plants (seal wear at day 12.5)

| Metric | Result |
|---|---|
| False drift alarms before wear | {s['false_alarms']} of {s['plants']} |
| Drift alarm after wear starts (median) | {s['alarm_h_median']:.0f} h |
| Change-point error (median) | {s['change_point_abs_err_h_median']:.0f} h |
| New cause (bearing temp → trip) found | {s['new_cause_found']} of {s['plants']} plants, median {s['new_cause_h_median'] or 0:.0f} h after wear |
| False causes added | {s['false_edges']} |
| Risk error now: old twin → updated twin | {s['risk_err_old_pts']:.1f} → {s['risk_err_new_pts']:.1f} pts |
"""
(ROOT / "results" / "drift_eval.md").write_text(md, encoding="utf-8")
print(md)
