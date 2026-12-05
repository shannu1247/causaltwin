"""Core tests. Run:  pytest -q"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from causaltwin.discovery import discover, score_graph  # noqa: E402
from causaltwin.ingest import load_plant_data  # noqa: E402
from causaltwin.recommend import recommend  # noqa: E402
from causaltwin.scm import CausalTwin  # noqa: E402
from causaltwin.simulator import (CONTROLS, TRUE_EDGES, VARIABLES, export_raw, simulate,  # noqa: E402
                                  true_risk)


@pytest.fixture(scope="module")
def plant(tmp_path_factory):
    d = tmp_path_factory.mktemp("plant")
    truth = simulate(15000, seed=3)
    export_raw(truth, d / "sensors.csv", d / "events.csv", seed=3)
    obs, report = load_plant_data(d / "sensors.csv", d / "events.csv")
    graph = discover(obs, n_chunks=2)
    twin = CausalTwin(graph, n_members=4).fit(obs)
    return truth, obs, report, graph, twin


def test_truth_decoy_has_no_effect(plant):
    truth = plant[0]
    assert true_risk(truth, {"coolant": 90}, n_paths=500) == pytest.approx(true_risk(truth, n_paths=500))
    assert true_risk(truth, {"valve": 80}, n_paths=500) < true_risk(truth, n_paths=500) - 0.2


def test_ingest_rebuilds_regular_series(plant):
    truth, obs, report, *_ = plant
    assert list(obs.columns) == VARIABLES
    assert len(obs) == len(truth)
    assert not obs.isna().any().any()
    for c in CONTROLS:  # setpoints rebuilt exactly from the event log
        np.testing.assert_allclose(obs[c].to_numpy(), truth[c].to_numpy(), atol=1e-3)
    assert report.trips == int(truth["failure"].sum())


def test_discovery_rejects_decoy_and_finds_causes(plant):
    graph = plant[3]
    found = graph.summary_edges(0.5)
    assert ("bearing_temp", "failure") not in found
    assert ("coolant", "failure") not in found
    assert ("pressure", "failure") in found
    assert score_graph(found, TRUE_EDGES)["precision"] >= 0.8


def test_what_if_tracks_truth(plant):
    truth, obs, _, _, twin = plant
    base = twin.what_if(obs, n_paths=200)
    cool = twin.what_if(obs, {"coolant": 90}, n_paths=200)
    valve = twin.what_if(obs, {"valve": 80}, n_paths=200)
    assert abs(cool.mean - base.mean) < 0.02                     # decoy lever: no effect
    assert valve.mean < base.mean - 0.15                         # real lever: big effect
    assert abs(valve.mean - true_risk(truth, {"valve": 80})) < 0.08
    assert valve.lo <= valve.mean <= valve.hi


def test_recommendation_meets_target_on_real_plant(plant):
    truth, obs, _, _, twin = plant
    rec = recommend(twin, obs, target=0.25, n_paths=150)
    best = rec["best"]
    assert best is not None and best["risk_hi"] <= 0.25
    coolant = next(o for o in rec["options"] if o["control"] == "coolant")
    assert not coolant["feasible"]
    assert true_risk(truth, {best["control"]: best["proposed"]}) <= 0.25 + 0.05
