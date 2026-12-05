"""Tests for experiments, the dynamic graph and the API. Run:  pytest -q"""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from causaltwin.discovery import discover  # noqa: E402
from causaltwin.dynamic import cusum_monitor, regime_test  # noqa: E402
from causaltwin.experiments import analyse, design, run_on_plant  # noqa: E402
from causaltwin.scm import CausalTwin  # noqa: E402
from causaltwin.simulator import Params, simulate, true_risk  # noqa: E402


@pytest.fixture(scope="module")
def healthy():
    truth = simulate(12000, seed=5)
    obs = truth.drop(columns="hazard")
    twin = CausalTwin(discover(obs, n_chunks=2), n_members=3).fit(obs)
    return truth, obs, twin


def test_experiment_rejects_fake_and_confirms_real_edge(healthy):
    truth, obs, twin = healthy
    safe = {"speed_sp": 80.0}
    fake = analyse(p := design(twin, obs, "coolant", "pressure", safe, seed=1), run_on_plant(p, truth.iloc[-1], seed=1))
    real = analyse(p := design(twin, obs, "valve", "pressure", safe, seed=2), run_on_plant(p, truth.iloc[-1], seed=2))
    assert fake.verdict == "rejected"
    assert real.verdict.startswith("confirmed")
    assert real.diff < 0                      # opening the valve lowers pressure


def test_wear_makes_temperature_a_real_cause():
    p = Params(wear_at=6000)
    df = simulate(9000, seed=2, params=p)
    assert true_risk(df, {"coolant": 90}, params=p, n_paths=800) < true_risk(df, params=p, n_paths=800) - 0.03


def test_no_drift_alarm_on_healthy_plant(healthy):
    _, obs, twin = healthy
    _, alarm, _ = cusum_monitor(twin, obs, from_row=6000)
    assert alarm is None


def test_regime_test_finds_new_cause():
    p = Params(wear_at=12000)
    obs = simulate(24000, seed=13, params=p).drop(columns="hazard")
    tests = regime_test(obs, ["pressure", "vibration"], 12000, len(obs))
    assert tests[0]["variable"] == "bearing_temp" and tests[0]["coef_after_change"] > 0


def test_api_endpoints():
    if not (ROOT / "data" / "sensors.csv").exists():
        pytest.skip("run scripts/setup_demo.py first")
    from fastapi.testclient import TestClient
    import api
    with TestClient(api.app) as c:
        assert c.get("/health").json()["status"] == "ok"
        assert "trip_risk_next_hour" in c.get("/status").json()
        g = c.get("/graph").json()
        assert "bearing_temp" not in g["causes_of_failure"] and "pressure" in g["causes_of_failure"]
        r = c.post("/what-if", json={"changes": {"valve": 75}}).json()
        assert r["after"]["risk"] < r["before"]["risk"]
        assert c.post("/what-if", json={"changes": {"pressure": 50}}).status_code == 422
        assert c.post("/recommend", json={"target_risk": 0.2}).json()["best"] is not None
