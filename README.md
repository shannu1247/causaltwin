# CausalTwin: AI that finds *why* a system is failing

Most predictive-maintenance AI says *"82% failure probability"*. CausalTwin says:

> **"Bearing temperature is high, but it is not the cause. Cooling it changes nothing.
> Reduce the speed setpoint from 90% to 82.6% (−8%): trip risk falls from 65% to 17% (90% range 14–20%)."**

and then **proves it** on a plant where the true causes are known.

## What it does

| Requirement | How CausalTwin does it |
|---|---|
| Ingest heterogeneous time-series + events | SCADA sensor CSV (1-min, dropouts, NaNs) + 5-min weather feed + event log (setpoint changes, trips) merged into one clean 1-min table, with a data-quality report |
| Discover causal relationships | **PCMCI** (tigramite) for sensors, plus a **logistic likelihood-ratio test** for rare trip events. Plant knowledge is stated openly: setpoints have no plant causes, and a trip does not cause sensors |
| Separate correlation from causation | An edge survives only if it still predicts the effect **after conditioning on every other candidate cause**. The hot bearing correlates with trips (≈0.4) but is rejected |
| Dynamic causal graph + confidence | Every edge has a p-value and a **stability score** (how often it reappears when discovery is re-run on separate time chunks). Unstable edges are flagged and not used |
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
                    what-if engine        smallest-fix recommender     investigator agent (LLM + tools)
                         └──────────────── Streamlit dashboard ────────────────┘
```

## The demo plant (and the trap)

A pump line with operator setpoints (`speed_sp`, `valve`, `coolant`), outside inputs (`load`, `ambient`),
sensors (`speed`, `current`, `pressure`, `vibration`, `bearing_temp`) and seal **trip** events.

True physics: `speed → pressure → trip`, `valve → pressure`, `pressure/speed → vibration → trip`,
and `speed/load → current → bearing_temp`. The **bearing temperature rises before trips but does not cause them**.
An alarm rule ("bearing hot → raise coolant") or a correlational model will push the wrong lever.

## Results

Scored against the known truth on **5 independently simulated plants** (`python scripts/run_eval.py --seeds 5`).
The "normal ML baseline" is a gradient-boosting trip predictor (AUC ≈ 0.76) whose what-if changes one input and re-predicts.

True risk now (no action): 69% in the next 60 min.

| Metric | CausalTwin | Normal ML baseline |
|---|---|---|
| Causal graph F1 vs truth | 0.94 (P 1.00, R 0.89) | n/a (no graph) |
| Decoy (bearing temp / coolant) correctly rejected | 100% | - |
| What-if risk error (MAE, pts) | 2.6 | 21.2 |
| Intervention effect error (MAE, pts) | 1.4 | 21.6 |
| True value inside 90% interval | 87% | no interval |
| Recommended fix: TRUE risk after (target 20%) | 20.0% | 52.5% |
| Fix really works (true risk <= 22.5%) | 80% | 20% |

Where it still fails (1 of 5 plants): the weak vibration → trip link did not pass the stability check, so risk was
under-estimated by ~7 points and the fix landed at 25% instead of 20%.

**Investigator agent** (token use and end-to-end latency, `python scripts/agent_benchmark.py`):

Model: openai/gpt-oss-120b (Groq)

| Scenario | Tools called | LLM calls | Input tokens | Output tokens | Total | End-to-end latency |
|---|---|---|---|---|---|---|
| Root cause (why?) | explain_variable | 2 | 1356 | 235 | 1591 | 1.63 s |
| What-if | what_if | 2 | 1380 | 233 | 1613 | 2.83 s |
| Smallest fix | recommend_fix | 2 | 1750 | 456 | 2206 | 14.98 s |

**Compute (CPU laptop, no GPU):** causal discovery ≈ 35–50 s (once, cached) · twin fit ≈ 1.5 s · one what-if ≈ 0.4 s ·
smallest-fix search ≈ 3–9 s.

## Run it

```bash
python -m venv venv && venv\Scripts\activate        # Windows (source venv/bin/activate on Linux/Mac)
pip install -r requirements.txt
echo GROQ_API_KEY=your_key > .env                   # only needed for the investigator agent
python scripts/setup_demo.py                        # simulate plant, discover graph, fit twin (~1 min)
streamlit run app.py                                # dashboard
python scripts/run_eval.py --seeds 5                # re-score against the known truth
pytest -q                                           # tests
```

Runs on a CPU laptop. No GPU, no training run, no fine-tuning.

## Honest limits

* Discovery assumes no hidden common causes among the measured variables (PCMCI's causal sufficiency).
  LPCMCI handles latent confounders and is the next step.
* On a real plant you cannot freely experiment. Here, what-ifs run on the twin, and only the final recommendation touches the plant.
* Results are on a simulator with known truth. That is what makes them measurable. A real plant would need a validation period.
* Weak, slow effects can be missed (ambient → bearing temperature in some runs).

## Project layout

```
causaltwin/simulator.py   ground-truth plant (used only to create data and to score)
causaltwin/ingest.py      heterogeneous data → clean table
causaltwin/discovery.py   PCMCI + event test + stability
causaltwin/scm.py         fitted causal twin + what-if engine
causaltwin/recommend.py   smallest safe intervention
causaltwin/baseline.py    normal-ML baseline (gradient boosting)
causaltwin/agent.py       LangGraph investigator agent
app.py                    Streamlit dashboard
scripts/                  setup_demo.py, run_eval.py, agent_benchmark.py
tests/                    pytest suite
```
