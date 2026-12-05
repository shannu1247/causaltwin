"""Score CausalTwin against the known truth over several random plants (seeds).

Usage:  python scripts/run_eval.py --seeds 5
Writes results/eval.json and results/eval.md
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from causaltwin.baseline import NaivePredictor  # noqa: E402
from causaltwin.discovery import score_graph  # noqa: E402
from causaltwin.pipeline import build_twin, generate_demo_data  # noqa: E402
from causaltwin.recommend import DEFAULT_COSTS, recommend  # noqa: E402
from causaltwin.simulator import CONTROL_BOUNDS, CONTROLS, TRUE_EDGES, true_risk  # noqa: E402

WHAT_IFS = [{}, {"valve": 60}, {"valve": 70}, {"valve": 80}, {"speed_sp": 85}, {"speed_sp": 80},
            {"speed_sp": 75}, {"coolant": 60}, {"coolant": 90}]
TARGET = 0.20


def naive_fix(nv: NaivePredictor, row, target: float):
    """What a team would do with the normal ML model: the cheapest setpoint
    change that its what-if says reaches the target."""
    best = None
    for c in CONTROLS:
        lo, hi = CONTROL_BOUNDS[c]
        for v in np.linspace(lo, hi, 91):
            if nv.risk(row, {c: v}) <= target:
                cost = abs(v - row[c]) * DEFAULT_COSTS[c]
                if best is None or cost < best[2]:
                    best = (c, float(v), cost)
    return best


def run_seed(seed: int) -> dict:
    d = ROOT / "data" / f"eval_seed{seed}"
    truth = generate_demo_data(d, seed=seed)
    obs, _, graph, twin, timings = build_twin(d, use_cache=False)
    out = {"seed": seed, "timings": timings}

    g = score_graph(graph.summary_edges(0.5), TRUE_EDGES)
    out["graph"] = {k: g[k] for k in ("precision", "recall", "f1", "shd")}
    out["graph"]["missing"], out["graph"]["extra"] = g["missing"], g["extra"]
    found = graph.summary_edges(0.5)
    out["decoy_rejected"] = ("bearing_temp", "failure") not in found and ("coolant", "failure") not in found

    nv = NaivePredictor().fit(obs)
    row = obs.iloc[-1]
    rows = []
    for wi in WHAT_IFS:
        tr = true_risk(truth, wi)
        r = twin.what_if(obs, wi)
        rows.append({"change": wi, "true": tr, "causal": r.mean, "lo": r.lo, "hi": r.hi,
                     "naive": nv.risk(row, wi)})
    base_true = rows[0]["true"]
    out["what_if"] = rows
    out["causal_mae"] = float(np.mean([abs(x["causal"] - x["true"]) for x in rows]))
    out["naive_mae"] = float(np.mean([abs(x["naive"] - x["true"]) for x in rows]))
    # effect = change in risk caused by the intervention (what actually matters)
    out["causal_effect_mae"] = float(np.mean([abs((x["causal"] - rows[0]["causal"]) - (x["true"] - base_true))
                                              for x in rows[1:]]))
    out["naive_effect_mae"] = float(np.mean([abs((x["naive"] - rows[0]["naive"]) - (x["true"] - base_true))
                                             for x in rows[1:]]))
    out["coverage_90"] = float(np.mean([x["lo"] - 0.02 <= x["true"] <= x["hi"] + 0.02 for x in rows]))

    t = time.perf_counter()
    rec = recommend(twin, obs, target=TARGET)
    out["timings"]["recommend_s"] = time.perf_counter() - t
    b = rec["best"]
    out["causal_fix"] = {"control": b["control"], "to": b["proposed"],
                         "true_risk_after": true_risk(truth, {b["control"]: b["proposed"]})} if b else None
    nf = naive_fix(nv, row, TARGET)
    out["naive_fix"] = {"control": nf[0], "to": nf[1], "true_risk_after": true_risk(truth, {nf[0]: nf[1]})} \
        if nf else None
    out["true_risk_now"] = base_true
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    a = ap.parse_args()
    results = []
    for s in range(a.seeds):
        t = time.perf_counter()
        r = run_seed(s)
        results.append(r)
        print(f"seed {s}: F1={r['graph']['f1']:.2f} decoy_rejected={r['decoy_rejected']} "
              f"effectMAE causal={r['causal_effect_mae']:.3f} naive={r['naive_effect_mae']:.3f} "
              f"fix={r['causal_fix']} naive_fix={r['naive_fix']} ({time.perf_counter() - t:.0f}s)", flush=True)

    def m(f):
        return float(np.mean([f(r) for r in results]))

    fixes = [r["causal_fix"] for r in results if r["causal_fix"]]
    nfixes = [r["naive_fix"] for r in results if r["naive_fix"]]
    summary = {
        "seeds": a.seeds,
        "graph_precision": m(lambda r: r["graph"]["precision"]),
        "graph_recall": m(lambda r: r["graph"]["recall"]),
        "graph_f1": m(lambda r: r["graph"]["f1"]),
        "graph_shd": m(lambda r: r["graph"]["shd"]),
        "decoy_rejected_rate": m(lambda r: r["decoy_rejected"]),
        "true_risk_now": m(lambda r: r["true_risk_now"]),
        "causal_risk_mae": m(lambda r: r["causal_mae"]),
        "naive_risk_mae": m(lambda r: r["naive_mae"]),
        "causal_effect_mae": m(lambda r: r["causal_effect_mae"]),
        "naive_effect_mae": m(lambda r: r["naive_effect_mae"]),
        "interval_coverage_90": m(lambda r: r["coverage_90"]),
        "causal_fix_true_risk_after": float(np.mean([f["true_risk_after"] for f in fixes])) if fixes else None,
        "causal_fix_success_rate": float(np.mean([f["true_risk_after"] <= TARGET + 0.025 for f in fixes]))
        if fixes else 0.0,
        "naive_fix_true_risk_after": float(np.mean([f["true_risk_after"] for f in nfixes])) if nfixes else None,
        "naive_fix_success_rate": float(np.mean([f["true_risk_after"] <= TARGET + 0.025 for f in nfixes]))
        if nfixes else 0.0,
        "discovery_s": m(lambda r: r["timings"]["discovery_s"]),
        "fit_s": m(lambda r: r["timings"]["fit_s"]),
        "recommend_s": m(lambda r: r["timings"]["recommend_s"]),
    }
    outdir = ROOT / "results"
    outdir.mkdir(exist_ok=True)
    (outdir / "eval.json").write_text(json.dumps({"summary": summary, "per_seed": results}, indent=2,
                                                 default=float))
    lines = ["| Metric | CausalTwin | Normal ML baseline |", "|---|---|---|",
             f"| Causal graph F1 vs truth | {summary['graph_f1']:.2f} (P {summary['graph_precision']:.2f}, "
             f"R {summary['graph_recall']:.2f}) | n/a (no graph) |",
             f"| Decoy (bearing temp / coolant) correctly rejected | {100 * summary['decoy_rejected_rate']:.0f}% | - |",
             f"| What-if risk error (MAE, pts) | {100 * summary['causal_risk_mae']:.1f} | "
             f"{100 * summary['naive_risk_mae']:.1f} |",
             f"| Intervention effect error (MAE, pts) | {100 * summary['causal_effect_mae']:.1f} | "
             f"{100 * summary['naive_effect_mae']:.1f} |",
             f"| True value inside 90% interval | {100 * summary['interval_coverage_90']:.0f}% | no interval |",
             f"| Recommended fix: TRUE risk after (target 20%) | "
             f"{100 * (summary['causal_fix_true_risk_after'] or 0):.1f}% | "
             f"{100 * (summary['naive_fix_true_risk_after'] or 0):.1f}% |",
             f"| Fix really works (true risk <= 22.5%) | {100 * summary['causal_fix_success_rate']:.0f}% | "
             f"{100 * summary['naive_fix_success_rate']:.0f}% |"]
    (outdir / "eval.md").write_text(
        f"# Evaluation over {a.seeds} simulated plants\n\nTrue risk now (no action): "
        f"{100 * summary['true_risk_now']:.0f}% in the next 60 min.\n\n" + "\n".join(lines) + "\n",
        encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
