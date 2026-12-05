# CausalTwin: AI that finds *why* a system is failing

Most predictive-maintenance AI says *"82% failure probability"*. CausalTwin says:

> **"Bearing temperature is high, but it is not the cause. Cooling it changes nothing.
> Reduce the speed setpoint from 90% to 82.6% (−8%): trip risk falls from 65% to 17% (90% range 14–20%)."**

and then **proves it** on a plant where the true causes are known. When unsure, it **tests** a cause with a safe
experiment; when the plant changes, it **notices** and updates its causal graph.

## What it does

| Requirement | How CausalTwin does it |
|---|---|
| Ingest heterogeneous time-series + events | SCADA sensor CSV (1-min, dropouts, NaNs) + 5-min weather feed + event log (setpoint changes, trips) merged into one clean 1-min table, with a data-quality report |
| Discover causal relationships | **PCMCI** (tigramite) for sensors, plus a **logistic likelihood-ratio test** for rare trip events. Plant knowledge is stated openly: setpoints have no plant causes, and a trip does not cause sensors |
| Separate correlation from causation | An edge survives only if it still predicts the effect **after conditioning on every other candidate cause**. The hot bearing correlates with trips (≈0.4) but is rejected |
| Causal graph + confidence | Every edge has a p-value and a **stability score** (how often it reappears when discovery is re-run on separate time chunks). Unstable edges are flagged and not used |
| Intervention-based causality | For uncertain edges, an **experiment planner** designs a randomised step test (12 × 40-min blocks), checks with the twin that trip risk stays below 35%, runs it, and analyses it with a drift-adjusted regression. The result overrules passive data: fake edges are rejected; real effects already explained by a known path add no redundant edge |
| Dynamic (continuously updated) graph | An hourly **Poisson CUSUM** checks whether trips exceed what the twin expects. On alarm it dates the change point, runs a **regime test** to find which variable became a new cause, adds it (forward selection, confirmed twice), and refits the trip equation. Each change is a new graph version |
| What-if simulator | A fitted structural causal model (one equation per variable, from its parents only). A what-if is a **do()-intervention** rolled forward 60 minutes |
| Predict downstream effect + uncertainty | Monte Carlo over process noise × an 8-member bootstrap ensemble → risk with a 90% interval |
| Smallest intervention | Per-lever bisection on the size of the change; **safe mode** requires the *upper* 90% bound to meet the target; levers are ranked by operating cost; useless levers are reported as "no meaningful effect" |
| Explanation layer | **Investigator agent** (LangGraph + Groq `openai/gpt-oss-120b`) that calls the engine as tools. The LLM never does the maths; every number it quotes comes from a tool |
| Demonstration | A simulated pump line with a **known true causal graph**, so accuracy is measured rather than claimed |

## Architecture

```
sensors.csv ─┐
weather 5-min├─► ingest (align, impute, rebuild setpoints from events) ─► clean 1-min table
events.csv ──┘                                                              │
                                                                            ▼
              causal discovery: PCMCI (sensors) + logistic LR test (trips) + chunk stability
                                                                            │
                                                     versioned causal graph (edges + confidence)
                                                                            ▼
              fitted SCM twin (per-node models on parents, 8-member bootstrap ensemble)
                         │                          │                          │
   what-if · smallest-fix recommender · experiment planner · drift monitor · investigator agent
                         └──────── Streamlit dashboard (8 tabs) + FastAPI REST API ────────┘
```

## The demo plant (and the trap)

A pump line with operator setpoints (`speed_sp`, `valve`, `coolant`), outside inputs (`load`, `ambient`),
sensors (`speed`, `current`, `pressure`, `vibration`, `bearing_temp`) and seal **trip** events.

True physics: `speed → pressure → trip`, `valve → pressure`, `pressure/speed → vibration → trip`,
and `speed/load → current → bearing_temp`. The **bearing temperature rises before trips but does not cause them**.
An alarm rule ("bearing hot → raise coolant") or a correlational model will push the wrong lever.

## Results

### 1. Static plant: finding causes, what-ifs and fixes

Scored against the known truth on **10 independently simulated plants** (`python scripts/run_eval.py --seeds 10`).
The "normal ML baseline" is a gradient-boosting trip predictor (AUC ≈ 0.76) whose what-if changes one input and re-predicts.

True risk now (no action): 69% in the next 60 min.

| Metric | CausalTwin | Normal ML baseline |
|---|---|---|
| Causal graph F1 vs truth | 0.92 (P 0.97, R 0.87) | n/a (no graph) |
| Decoy (bearing temp / coolant) correctly rejected | 100% | - |
| What-if risk error (MAE, pts) | 3.1 | 23.9 |
| Intervention effect error (MAE, pts) | 1.8 | 21.4 |
| True value inside 90% interval | 83% | no interval |
| Recommended fix: TRUE risk after (target 20%) | 21.4% | 60.2% |
| Fix really works (true risk <= 22.5%) | 60% | 10% |

The recommended fixes land between 14% and 26% real risk (from 69%). They are within 2.5 points of target on 6 of 10 plants;
on the rest the twin is a few points optimistic, usually because a weak trip cause (vibration) was missed.

### 2. Intervention experiments (demo plant, dashboard tab 7)

| Edge tested | Measured | Twin predicted | Verdict |
|---|---|---|---|
| coolant → pressure (uncertain) | −0.1 bar (p = 0.91) | 0 | rejected: passive data was fooled |
| speed setpoint → pressure (uncertain) | +9.2 bar | +10.0 bar | real, explained by speed → pressure path |
| valve → pressure (check) | −10.5 bar | −10.5 bar | confirmed, twin matches |
| coolant → bearing temp (check) | −2.9 °C | −2.9 °C | confirmed, twin matches |

### 3. Dynamic graph: the seal wears (`python scripts/run_drift.py`, dashboard tab 8)

Seal wear starts **2026-11-13 12:00:00** (bearing temperature becomes a real cause of trips).

| | Result |
|---|---|
| Drift alarm (twin stops explaining trips) | 2026-11-14 23:59:00 (+36 h)
| Change point estimated | 2026-11-14 10:59:00 (+23 h vs truth) |
| New trip cause confirmed | bearing_temp at 2026-11-16 23:59:00 (+84 h)
| False alarm before wear | no |

| | Old twin (healthy period) | Updated twin (after change) | Real plant |
|---|---|---|---|
| Trip causes | pressure | bearing_temp, pressure | pressure, vibration, bearing_temp |
| Risk now | 15% | 40% | 35% |
| Risk with coolant 90 L/min | 15% | 19% | 20% |
| Old twin's fix | valve 55 → 55.3 | | true risk after: 34% |
| Updated twin's fix | valve 55 → 72.2 | | true risk after: 15% |

Scored on **6 plants never used for tuning** (`python scripts/eval_drift.py`):

| Metric | Result |
|---|---|
| False drift alarms before wear | 1 of 6 |
| Drift alarm after wear starts (median) | 13 h |
| Change-point error (median) | 5 h |
| New cause (bearing temp → trip) found | 5 of 6 plants, median 70 h after wear |
| False causes added | 1 |
| Risk error now: old twin → updated twin | 18.8 → 8.0 pts |

**Investigator agent** (token use and end-to-end latency, `python scripts/agent_benchmark.py`):

Model: openai/gpt-oss-120b (Groq)

| Scenario | Tools called | LLM calls | Input tokens | Output tokens | Total | End-to-end latency |
|---|---|---|---|---|---|---|
| Root cause (why?) | explain_variable | 2 | 1356 | 235 | 1591 | 1.63 s |
| What-if | what_if | 2 | 1380 | 233 | 1613 | 2.83 s |
| Smallest fix | recommend_fix | 2 | 1750 | 456 | 2206 | 14.98 s |

**Compute (Intel Core i7-1355U laptop, 16 GB RAM, no GPU):** causal discovery 17–51 s (once, cached) · twin fit 0.6–1.6 s ·
one what-if 0.2–0.4 s · smallest-fix search 3–9 s · experiment plan 0.2 s · hourly drift check < 0.03 s · regime test 0.3 s ·
API `/what-if` ≈ 0.3 s.

## Run it

```bash
python -m venv venv && venv\Scripts\activate        # Windows (source venv/bin/activate on Linux/Mac)
pip install -r requirements.txt
echo GROQ_API_KEY=your_key > .env                   # only needed for the investigator agent
python scripts/setup_demo.py                        # simulate plant, discover graph, fit twin (~1 min)
python scripts/run_drift.py                         # seal-wear scenario for the dynamic graph (~30 s)
streamlit run app.py                                # dashboard (8 tabs)
uvicorn api:app --port 8000                         # REST API, docs at http://localhost:8000/docs
python scripts/run_eval.py --seeds 10               # re-score against the known truth (~15 min)
python scripts/eval_drift.py                        # dynamic graph on 6 unseen plants (~3 min)
python scripts/agent_benchmark.py                   # agent tokens + latency
pytest -q                                           # 10 tests
```

Runs on a CPU laptop. No GPU, no training run, no fine-tuning.

## Honest limits

* Discovery assumes no hidden common causes among the measured variables (PCMCI's causal sufficiency).
  LPCMCI handles latent confounders and is the next step.
* On a real plant, experiments need operator approval and a maintenance window. Here the plant simulator stands in.
* The dynamic graph detected the new cause in 5 of 6 unseen plants, with 1 false alarm and 1 false cause added.
* Results are on a simulator with known truth. That is what makes them measurable. A real plant would need a validation period.
* Weak, slow effects can be missed (ambient → bearing temperature in some runs).

## Project layout

```
causaltwin/simulator.py   ground-truth plant (used only to create data and to score)
causaltwin/ingest.py      heterogeneous data → clean table
causaltwin/discovery.py   PCMCI + event test + stability
causaltwin/scm.py         fitted causal twin + what-if engine
causaltwin/recommend.py   smallest safe intervention
causaltwin/experiments.py intervention experiment planner + analysis
causaltwin/dynamic.py     drift monitor (CUSUM), change point, regime test, graph versions
causaltwin/baseline.py    normal-ML baseline (gradient boosting)
causaltwin/agent.py       LangGraph investigator agent
app.py                    Streamlit dashboard (8 tabs)
api.py                    FastAPI REST service
scripts/                  setup_demo, run_eval, run_drift, eval_drift, agent_benchmark
tests/                    pytest suite
```
