"""Create the demo plant data and build the causal twin (cached).

Usage:  python scripts/setup_demo.py [--seed 0]
"""
import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from causaltwin.discovery import score_graph  # noqa: E402
from causaltwin.pipeline import build_twin, generate_demo_data  # noqa: E402
from causaltwin.simulator import TRUE_EDGES  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    t = time.perf_counter()
    generate_demo_data(ROOT / "data", seed=a.seed)
    obs, report, graph, twin, timings = build_twin(ROOT / "data", use_cache=False)
    print("data quality:", report.as_dict())
    print("timings:", {k: round(v, 2) for k, v in timings.items()})
    s = score_graph(graph.summary_edges(0.5), TRUE_EDGES)
    print(f"graph vs truth: precision={s['precision']:.2f} recall={s['recall']:.2f} f1={s['f1']:.2f}")
    print(f"done in {time.perf_counter() - t:.0f}s -> now run:  streamlit run app.py")
