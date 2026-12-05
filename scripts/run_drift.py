"""Dynamic-graph scenario: the seal wears on day 12.5 and bearing temperature
becomes a REAL cause of trips. Does CausalTwin notice, and does its advice change?

Usage:  python scripts/run_drift.py [--seed 11]
Writes data/drift/ (raw files + cached result) and results/drift.json / drift.md
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from causaltwin.discovery import discover  # noqa: E402
from causaltwin.dynamic import run_dynamic, updated_twin  # noqa: E402
from causaltwin.ingest import load_plant_data  # noqa: E402
from causaltwin.recommend import recommend  # noqa: E402
from causaltwin.scm import CausalTwin  # noqa: E402
from causaltwin.simulator import Params, export_raw, simulate, true_risk  # noqa: E402

# The wear scenario ends at a milder operating point than the main demo.
DRIFT_SETPOINTS = {"speed_sp": 84.0, "valve": 55.0, "coolant": 35.0}

WEAR_AT = 18000           # minute 18000 = day 12.5
WINDOW = 7 * 1440


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=13)
    a = ap.parse_args()
    d = ROOT / "data" / "drift"
    d.mkdir(parents=True, exist_ok=True)
    params = Params(wear_at=WEAR_AT)
    t0 = time.perf_counter()
    truth = simulate(30000, seed=a.seed, params=params, final_setpoints=DRIFT_SETPOINTS)
    truth.to_pickle(d / "truth.pkl")
    pickle.dump(params, open(d / "params.pkl", "wb"))
    export_raw(truth, d / "sensors.csv", d / "events.csv", seed=a.seed)
    obs, _ = load_plant_data(d / "sensors.csv", d / "events.csv")

    old_twin = CausalTwin(discover(obs.iloc[:WINDOW], n_chunks=4)).fit(obs.iloc[:WINDOW])
    res = run_dynamic(obs, old_twin, commission_rows=WINDOW)
    new_twin = updated_twin(old_twin, obs, res)
    wear_time = obs.index[WEAR_AT]
    hrs = lambda t: (t - wear_time).total_seconds() / 3600 if t is not None else None  # noqa: E731
    out = {"wear_start": str(wear_time),
           "drift_alarm": str(res.alarm_time) if res.alarm_time is not None else None,
           "alarm_delay_h": hrs(res.alarm_time),
           "change_point_estimate": str(res.change_point) if res.change_point is not None else None,
           "change_point_error_h": hrs(res.change_point),
           "new_edges": res.new_edges,
           "edge_detected": str(res.detected_time) if res.detected_time is not None else None,
           "edge_delay_h": hrs(res.detected_time),
           "false_alarm_before_wear": res.alarm_time is not None and res.alarm_time < wear_time,
           "versions": res.versions,
           "true_risk_now": true_risk(truth, params=params)}
    detect = res.detected_time
    for name, tw in [("old_twin", old_twin), ("updated_twin", new_twin)]:
        rec = recommend(tw, obs, target=0.20)
        b = rec["best"]
        cool = tw.what_if(obs, {"coolant": 90})
        out[name] = {"predicted_risk_now": rec["baseline"]["risk"],
                     "predicted_risk_coolant_90": cool.mean,
                     "best_fix": b, "best_fix_true_risk": true_risk(truth, {b["control"]: b["proposed"]}, params=params)
                     if b else None,
                     "trip_causes": sorted({s for s, _ in tw.parents["failure"]})}
    out["true_risk_coolant_90"] = true_risk(truth, {"coolant": 90}, params=params)
    out["runtime_s"] = time.perf_counter() - t0
    pickle.dump(res, open(d / "dynamic.pkl", "wb"))
    pickle.dump({"old": old_twin, "new": new_twin}, open(d / "twins.pkl", "wb"))
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "drift.json").write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")
    o, n = out["old_twin"], out["updated_twin"]
    md = [
        "# Dynamic graph: seal wear scenario",
        "",
        f"Seal wear starts **{out['wear_start']}** (bearing temperature becomes a real cause of trips).",
        "",
        "| | Result |", "|---|---|",
        f"| Drift alarm (twin stops explaining trips) | {out['drift_alarm']} (+{out['alarm_delay_h']:.0f} h)"
        if out["drift_alarm"] else "| Drift alarm | not raised |",
        f"| Change point estimated | {out['change_point_estimate']} ({out['change_point_error_h']:+.0f} h vs truth) |"
        if out["change_point_estimate"] else "| Change point | - |",
        f"| New trip cause confirmed | {', '.join(s for s, _ in out['new_edges'])} at {out['edge_detected']} "
        f"(+{out['edge_delay_h']:.0f} h)" if detect is not None else "| New trip cause | not detected |",
        f"| False alarm before wear | {'yes' if out['false_alarm_before_wear'] else 'no'} |",
        "",
        "| | Old twin (healthy period) | Updated twin (after change) | Real plant |", "|---|---|---|---|",
        f"| Trip causes | {', '.join(o['trip_causes'])} | {', '.join(n['trip_causes'])} | pressure, vibration, bearing_temp |",
        f"| Risk now | {100 * o['predicted_risk_now']:.0f}% | {100 * n['predicted_risk_now']:.0f}% | "
        f"{100 * out['true_risk_now']:.0f}% |",
        f"| Risk with coolant 90 L/min | {100 * o['predicted_risk_coolant_90']:.0f}% | "
        f"{100 * n['predicted_risk_coolant_90']:.0f}% | {100 * out['true_risk_coolant_90']:.0f}% |",
    ]
    for name, r in [("Old", o), ("Updated", n)]:
        if r["best_fix"]:
            b = r["best_fix"]
            md.append(f"| {name} twin's fix | {b['control']} {b['current']:g} → {b['proposed']:.1f} | | true risk after: "
                      f"{100 * r['best_fix_true_risk']:.0f}% |")
    (ROOT / "results" / "drift.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    print(f"runtime {out['runtime_s']:.0f}s")


if __name__ == "__main__":
    main()
