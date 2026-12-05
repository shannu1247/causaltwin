"""CausalTwin as a service (REST API).

Run:   uvicorn api:app --port 8000        Docs:  http://localhost:8000/docs

The same engine the dashboard uses, exposed so a SCADA/historian system,
a ticketing tool or another agent can call it.
"""
from __future__ import annotations

import time
from contextlib import asynccontextmanager
from pathlib import Path

import networkx as nx
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from causaltwin.pipeline import build_twin
from causaltwin.recommend import recommend
from causaltwin.simulator import CONTROL_BOUNDS, CONTROLS, TARGET

DATA = Path(__file__).parent / "data"
STATE: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    obs, report, graph, twin, timings = build_twin(DATA)
    STATE.update(obs=obs, report=report, graph=graph, twin=twin, timings=timings)
    yield
    STATE.clear()


app = FastAPI(title="CausalTwin API", version="1.0",
              description="Causal digital twin: why a system is failing and the smallest fix.", lifespan=lifespan)


class WhatIfIn(BaseModel):
    changes: dict[str, float] = Field(default_factory=dict, examples=[{"valve": 70}])
    horizon_min: int = Field(60, ge=5, le=240)


class RecommendIn(BaseModel):
    target_risk: float = Field(0.20, gt=0, lt=1)
    safe_mode: bool = True
    horizon_min: int = Field(60, ge=5, le=240)


class AskIn(BaseModel):
    question: str = Field(..., min_length=3, max_length=500)


def _timed(fn):
    t = time.perf_counter()
    out = fn()
    out["latency_ms"] = round(1000 * (time.perf_counter() - t), 1)
    return out


@app.get("/health")
def health():
    return {"status": "ok", "rows": len(STATE["obs"]), "edges": len(STATE["graph"].edges)}


@app.get("/status")
def status():
    def run():
        r = STATE["twin"].what_if(STATE["obs"])
        now = STATE["obs"].iloc[-1]
        return {"time": str(STATE["obs"].index[-1]), "trip_risk_next_hour": r.as_dict(),
                "readings": {c: round(float(now[c]), 3) for c in STATE["obs"].columns if c != TARGET},
                "data_quality": STATE["report"].as_dict()}
    return _timed(run)


@app.get("/graph")
def graph(min_confidence: float = 0.5):
    g = nx.DiGraph()
    edges = [e for e in STATE["graph"].edges if e.confidence >= min_confidence]
    g.add_edges_from((e.source, e.target) for e in edges)
    return {"edges": [e.as_dict() for e in STATE["graph"].edges],
            "trusted_min_confidence": min_confidence,
            "causes_of_failure": sorted(nx.ancestors(g, TARGET)) if TARGET in g else []}


@app.post("/what-if")
def what_if(body: WhatIfIn):
    for c, v in body.changes.items():
        if c not in CONTROLS:
            raise HTTPException(422, f"'{c}' is not a setpoint; choose from {CONTROLS}")
        lo, hi = CONTROL_BOUNDS[c]
        if not lo <= v <= hi:
            raise HTTPException(422, f"{c}={v} outside safe limits [{lo}, {hi}]")

    def run():
        base = STATE["twin"].what_if(STATE["obs"], horizon=body.horizon_min)
        r = STATE["twin"].what_if(STATE["obs"], body.changes, horizon=body.horizon_min)
        return {"changes": body.changes, "before": base.as_dict(), "after": r.as_dict(),
                "change_in_risk_pts": round(100 * (r.mean - base.mean), 2)}
    return _timed(run)


@app.post("/recommend")
def recommend_fix(body: RecommendIn):
    return _timed(lambda: recommend(STATE["twin"], STATE["obs"], target=body.target_risk, safe=body.safe_mode,
                                    horizon=body.horizon_min))


@app.post("/ask")
def ask(body: AskIn):
    if "agent" not in STATE:
        from causaltwin.agent import Investigator, TwinSession
        STATE["agent"] = Investigator(TwinSession(STATE["obs"], STATE["twin"]))
    return STATE["agent"].ask(body.question)
