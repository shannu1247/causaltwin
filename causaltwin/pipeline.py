"""End-to-end build: raw files -> clean data -> causal graph -> fitted twin."""
from __future__ import annotations

import pickle
import time
from pathlib import Path

from .discovery import discover
from .ingest import load_plant_data
from .scm import CausalTwin
from .simulator import export_raw, simulate


def generate_demo_data(data_dir: str | Path, seed: int = 0, n_steps: int = 30000):
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    truth = simulate(n_steps, seed=seed)
    truth.to_pickle(data_dir / "truth.pkl")  # used ONLY for scoring, never by the engine
    export_raw(truth, data_dir / "sensors.csv", data_dir / "events.csv", seed=seed)
    return truth


def build_twin(data_dir: str | Path, use_cache: bool = True):
    """Returns (observed_df, quality_report, graph, twin, timings)."""
    data_dir = Path(data_dir)
    timings = {}
    t = time.perf_counter()
    obs, report = load_plant_data(data_dir / "sensors.csv", data_dir / "events.csv")
    timings["ingest_s"] = time.perf_counter() - t

    cache = data_dir / "graph.pkl"
    t = time.perf_counter()
    if use_cache and cache.exists() and cache.stat().st_mtime > (data_dir / "sensors.csv").stat().st_mtime:
        graph = pickle.loads(cache.read_bytes())
    else:
        graph = discover(obs)
        cache.write_bytes(pickle.dumps(graph))
    timings["discovery_s"] = time.perf_counter() - t

    t = time.perf_counter()
    twin = CausalTwin(graph).fit(obs)
    timings["fit_s"] = time.perf_counter() - t
    return obs, report, graph, twin, timings
