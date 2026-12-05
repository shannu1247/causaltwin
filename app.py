"""CausalTwin dashboard.  Run:  streamlit run app.py"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from causaltwin.agent import Investigator, TwinSession
from causaltwin.baseline import NaivePredictor, future_trip
from causaltwin.discovery import score_graph
from causaltwin.pipeline import build_twin
from causaltwin.recommend import recommend
from causaltwin.simulator import CONTROL_BOUNDS, CONTROLS, TARGET, TRUE_EDGES, UNITS, true_risk

ROOT = Path(__file__).parent
DATA = ROOT / "data"
HORIZON = 60

st.set_page_config(page_title="CausalTwin", page_icon="🧭", layout="wide")

POS = {"speed_sp": (0, 3), "valve": (0, 1.3), "coolant": (0, -0.6), "load": (1.6, 4.6),
       "ambient": (3.2, -1.4), "speed": (1.6, 3), "current": (3.2, 4.1), "pressure": (3.2, 2),
       "vibration": (4.8, 3.2), "bearing_temp": (4.8, 0.2), "failure": (6.4, 2)}
KIND_COLOR = {"control": "#2f6fdf", "exogenous": "#8a8f98", "sensor": "#1f9d74", "target": "#d64545"}


def kind(v):
    if v in CONTROLS:
        return "control"
    if v in ("load", "ambient"):
        return "exogenous"
    return "target" if v == TARGET else "sensor"


@st.cache_resource(show_spinner="Building the causal twin (first run discovers the graph, ~30 s)...")
def load_all():
    obs, report, graph, twin, timings = build_twin(DATA)
    truth = pd.read_pickle(DATA / "truth.pkl") if (DATA / "truth.pkl").exists() else None
    naive = NaivePredictor(HORIZON).fit(obs)
    return obs, report, graph, twin, timings, truth, naive


if not (DATA / "sensors.csv").exists():
    st.error("No data yet. Run:  python scripts/setup_demo.py")
    st.stop()

obs, report, graph, twin, timings, truth, naive = load_all()
now = obs.iloc[-1]

st.title("CausalTwin")
st.caption("Finds **why** the pump line is heading for a trip, tests what-if changes on a causal "
           "digital twin, and recommends the smallest safe fix.")

tabs = st.tabs(["1 · Status", "2 · Causal graph", "3 · What-if", "4 · Smallest fix",
                "5 · Ask the investigator", "6 · Evaluation", "7 · Experiments", "8 · Graph over time"])


# ------------------------------------------------------------------ 1. status
with tabs[0]:
    base = twin.what_if(obs, horizon=HORIZON)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Trip risk, next 60 min", f"{100 * base.mean:.0f}%", help="Causal twin estimate")
    c1.caption(f"90% range {100 * base.lo:.0f}–{100 * base.hi:.0f}%")
    z = (now["bearing_temp"] - obs["bearing_temp"].mean()) / obs["bearing_temp"].std()
    c2.metric("Bearing temperature", f"{now['bearing_temp']:.1f} °C", f"{z:+.1f} σ vs normal",
              delta_color="inverse")
    c3.metric("Discharge pressure", f"{now['pressure']:.1f} bar",
              f"{(now['pressure'] - obs['pressure'].mean()) / obs['pressure'].std():+.1f} σ",
              delta_color="inverse")
    c4.metric("Trips in history", f"{report.trips}", f"{report.rows_expected / 1440:.0f} days of data",
              delta_color="off")
    if z > 1:
        st.warning("🔥 Bearing temperature is high. A classic alarm rule says: *increase coolant*. "
                   "Is the hot bearing actually the cause? → see tabs 2 and 3.")

    win = obs.iloc[-6 * 60:]
    fig = go.Figure()
    for v in ["pressure", "vibration", "bearing_temp", "speed"]:
        s = win[v]
        fig.add_scatter(x=win.index, y=(s - obs[v].mean()) / obs[v].std(), name=f"{v} ({UNITS[v]})",
                        mode="lines")
    for ts in win.index[win[TARGET] > 0]:
        fig.add_vline(x=ts, line_color="#d64545", line_dash="dot")
    fig.update_layout(height=340, margin=dict(l=10, r=10, t=30, b=10),
                      title="Last 6 hours (standardised; red dotted = trip)", yaxis_title="σ from normal")
    st.plotly_chart(fig, width="stretch")

    with st.expander("Data ingestion & quality (heterogeneous sources)"):
        st.write("**Sources:** SCADA sensor CSV (1-min, with dropouts), weather feed (5-min, ambient), "
                 "event log (operator setpoint changes, trips).")
        st.json(report.as_dict())


# ------------------------------------------------------------ 2. causal graph
def graph_figure(highlight_truth: bool) -> go.Figure:
    fig = go.Figure()
    for e in graph.edges:
        x0, y0 = POS[e.source]
        x1, y1 = POS[e.target]
        trusted = e.confidence >= 0.5
        color = "#d64545" if e.target == TARGET else ("#444" if trusted else "#bbb")
        fig.add_annotation(x=x1, y=y1, ax=x0, ay=y0, xref="x", yref="y", axref="x", ayref="y",
                           showarrow=True, arrowhead=3, arrowsize=1.4, standoff=22, startstandoff=18,
                           arrowwidth=1 + 3 * min(1.0, abs(e.strength) * (1 if e.target != TARGET else 0.3))
                           if trusted else 1, arrowcolor=color, opacity=1 if trusted else 0.6)
    if highlight_truth:
        found = graph.summary_edges(0.5)
        for s_, t_ in TRUE_EDGES - found:
            x0, y0 = POS[s_]
            x1, y1 = POS[t_]
            fig.add_annotation(x=x1, y=y1, ax=x0, ay=y0, xref="x", yref="y", axref="x", ayref="y",
                               showarrow=True, arrowhead=3, standoff=22, startstandoff=18,
                               arrowcolor="#e0a800", arrowwidth=2, text="")
    for v, (x, y) in POS.items():
        k = kind(v)
        decoy = v == "bearing_temp"
        fig.add_scatter(x=[x], y=[y], mode="markers+text", text=[v], textposition="bottom center",
                        marker=dict(size=34, color=KIND_COLOR[k],
                                    line=dict(width=4 if decoy else 1, color="#e0a800" if decoy else "#fff")),
                        hovertext=f"{v} ({UNITS[v]}) – {k}", hoverinfo="text", showlegend=False)
    fig.update_xaxes(visible=False, range=[-0.6, 7])
    fig.update_yaxes(visible=False, range=[-2, 5.2])
    fig.update_layout(height=520, margin=dict(l=0, r=0, t=10, b=0), plot_bgcolor="rgba(0,0,0,0)")
    return fig


with tabs[1]:
    left, right = st.columns([3, 2])
    with left:
        show_truth = st.toggle("Show true graph's missed edges (only possible in simulation)", value=False)
        st.plotly_chart(graph_figure(show_truth), width="stretch")
        st.caption("● blue = operator setpoint · grey = outside input · green = sensor · red = trip. "
                   "Dark arrow = trusted cause (stable in ≥50% of data chunks), light = uncertain (not used). "
                   "Yellow ring = the hot bearing." + (" Yellow arrows = true causes we missed." if show_truth else ""))
    with right:
        st.subheader("Correlation ≠ causation")
        fut = future_trip(obs, HORIZON)
        import networkx as nx
        g = nx.DiGraph()
        g.add_edges_from(graph.summary_edges(0.5))
        anc = nx.ancestors(g, TARGET) if TARGET in g else set()
        rows = []
        for v in obs.columns:
            if v == TARGET:
                continue
            rows.append({"variable": v, "corr. with trip (next hour)": round(float(obs[v].corr(fut)), 2),
                         "causes trips?": "✅ yes" if v in anc else "❌ no"})
        st.dataframe(pd.DataFrame(rows).sort_values("corr. with trip (next hour)", ascending=False),
                     hide_index=True, width="stretch")
        st.info("Bearing temperature moves with trips (correlation ≈ 0.4) but has **no causal path** "
                "to a trip: it is a symptom of speed and load.")
        if truth is not None:
            s = score_graph(graph.summary_edges(0.5), TRUE_EDGES)
            st.caption(f"Accuracy vs the plant's true graph: precision {s['precision']:.2f}, "
                       f"recall {s['recall']:.2f}, F1 {s['f1']:.2f}")
    with st.expander("Edge table (lags in minutes, strength = partial correlation / logistic coef.)"):
        st.dataframe(graph.to_frame().round(4), hide_index=True, width="stretch")


# ----------------------------------------------------------------- 3. what-if
with tabs[2]:
    st.write("Change setpoints and the twin simulates the next 60 minutes **through the causal graph** "
             "(a do()-intervention), with Monte Carlo noise and a bootstrap model ensemble.")
    cols = st.columns(3)
    setting = {}
    for c, col in zip(CONTROLS, cols):
        lo, hi = CONTROL_BOUNDS[c]
        setting[c] = col.slider(f"{c} ({UNITS[c]})", float(lo), float(hi), float(now[c]), 0.5)
    changes = {c: v for c, v in setting.items() if abs(v - now[c]) > 1e-9}
    t0 = time.perf_counter()
    base = twin.what_if(obs, horizon=HORIZON)
    r = twin.what_if(obs, changes, horizon=HORIZON)
    dt = time.perf_counter() - t0
    naive_r = naive.risk(now, changes)
    m1, m2, m3 = st.columns(3)
    m1.metric("Causal twin: risk after change", f"{100 * r.mean:.1f}%", f"{100 * (r.mean - base.mean):+.1f} pts",
              delta_color="inverse")
    m1.caption(f"90% range {100 * r.lo:.1f}–{100 * r.hi:.1f}% · computed in {dt:.2f}s")
    m2.metric("Normal ML model says", f"{100 * naive_r:.1f}%",
              f"{100 * (naive_r - naive.risk(now)):+.1f} pts", delta_color="inverse")
    m2.caption("Gradient boosting on current readings; changes one input, holds the rest fixed.")
    if truth is not None:
        if m3.button("Check against the real plant", type="primary"):
            tr = true_risk(truth, changes, HORIZON)
            tb = true_risk(truth, {}, HORIZON)
            m3.metric("Real plant (simulator truth)", f"{100 * tr:.1f}%", f"{100 * (tr - tb):+.1f} pts",
                      delta_color="inverse")
    fig = go.Figure()
    t = np.arange(1, HORIZON + 1)
    for v in ["pressure", "vibration", "bearing_temp"]:
        fig.add_scatter(x=t, y=base.paths[v], name=f"{v} – now", line=dict(dash="dot"))
        fig.add_scatter(x=t, y=r.paths[v], name=f"{v} – after change")
    fig.update_layout(height=330, margin=dict(l=10, r=10, t=30, b=10), xaxis_title="minutes ahead",
                      title="Predicted sensor paths")
    st.plotly_chart(fig, width="stretch")


# ------------------------------------------------------------ 4. smallest fix
with tabs[3]:
    a, b, c = st.columns(3)
    target = a.slider("Target trip risk (next 60 min)", 0.05, 0.5, 0.20, 0.01)
    safe = b.toggle("Safe mode (upper 90% bound must meet target)", value=True)
    if c.button("Find the smallest fix", type="primary") or "rec" not in st.session_state:
        t0 = time.perf_counter()
        st.session_state.rec = recommend(twin, obs, target=target, safe=safe, horizon=HORIZON)
        st.session_state.rec_time = time.perf_counter() - t0
    rec = st.session_state.rec
    best = rec["best"]
    if best:
        st.success(f"**Recommendation:** change **{best['control']}** from {best['current']:g} to "
                   f"**{best['proposed']:.1f} {best['unit']}** ({best['change_pct']:+.1f}%). Predicted risk "
                   f"{100 * rec['baseline']['risk']:.0f}% → **{100 * best['risk']:.0f}%** "
                   f"(90% range {100 * best['risk_lo']:.0f}–{100 * best['risk_hi']:.0f}%).")
    else:
        st.error("No single setpoint reaches the target within safe limits.")
    st.dataframe(pd.DataFrame(rec["options"])[["control", "current", "proposed", "change_pct", "risk", "risk_lo",
                                               "risk_hi", "cost", "note"]], hide_index=True, width="stretch")
    st.caption(f"Cost = {rec['cost_units']}. Search took {st.session_state.rec_time:.1f}s.")
    if truth is not None and best:
        st.subheader("Proof on the real plant")
        tb = true_risk(truth, {}, HORIZON)
        tr = true_risk(truth, {best["control"]: best["proposed"]}, HORIZON)
        tc = true_risk(truth, {"coolant": CONTROL_BOUNDS["coolant"][1]}, HORIZON)
        p1, p2, p3 = st.columns(3)
        p1.metric("Do nothing", f"{100 * tb:.0f}%")
        p2.metric(f"Our fix ({best['control']} → {best['proposed']:.1f})", f"{100 * tr:.0f}%",
                  f"{100 * (tr - tb):+.0f} pts", delta_color="inverse")
        p3.metric("Alarm-rule fix (max coolant)", f"{100 * tc:.0f}%", f"{100 * (tc - tb):+.0f} pts",
                  delta_color="inverse")


# --------------------------------------------------------- 5. investigator
with tabs[4]:
    if not os.getenv("GROQ_API_KEY"):
        from dotenv import load_dotenv
        load_dotenv(ROOT / ".env")
    if not os.getenv("GROQ_API_KEY"):
        st.warning("Set GROQ_API_KEY in .env to use the investigator agent.")
    else:
        if "inv" not in st.session_state:
            st.session_state.inv = Investigator(TwinSession(obs, twin, HORIZON))
            st.session_state.chat = []
        examples = ["The bearing is running hot. Is that why the line might trip?",
                    "What is the smallest safe change to get the trip risk under 20%?",
                    "What happens if I open the valve to 75%?"]
        ex = st.columns(len(examples))
        clicked = next((q for q, col in zip(examples, ex) if col.button(q)), None)
        q = st.chat_input("Ask why the line may trip, or what to change...") or clicked
        if q:
            with st.spinner("Investigating with the causal engine..."):
                st.session_state.chat.append(st.session_state.inv.ask(q))
        for rec_ in reversed(st.session_state.chat):
            with st.chat_message("user"):
                st.write(rec_["question"])
            with st.chat_message("assistant"):
                st.markdown(rec_["answer"])
                st.caption(f"tools: {', '.join(rec_['tools_used']) or 'none'} · LLM calls {rec_['llm_calls']} · "
                           f"tokens {rec_['tokens']['input_tokens']} in / {rec_['tokens']['output_tokens']} out · "
                           f"{rec_['latency_s']} s · {rec_['model']}")


# ------------------------------------------------------------ 6. evaluation
with tabs[5]:
    ev = ROOT / "results" / "eval.md"
    if ev.exists():
        st.markdown(ev.read_text(encoding="utf-8"))
        js = json.loads((ROOT / "results" / "eval.json").read_text())
        st.caption(f"Pipeline timings (CPU only, mean): discovery {js['summary']['discovery_s']:.0f}s · "
                   f"fit {js['summary']['fit_s']:.1f}s · recommendation {js['summary']['recommend_s']:.1f}s")
    else:
        st.info("Run  python scripts/run_eval.py --seeds 5  to score the engine against the known truth.")
    st.caption(f"This session: ingest {timings['ingest_s']:.2f}s · discovery {timings['discovery_s']:.1f}s "
               f"(cached) · fit {timings['fit_s']:.1f}s")


# ------------------------------------------------------------ 7. experiments
with tabs[6]:
    from causaltwin.experiments import analyse, design, run_on_plant, uncertain_edges

    st.write("Passive data can only show that things **move together**. To prove that changing X changes Y, "
             "the engine **plans a small, safe, randomised step test**, runs it, and lets the result overrule "
             "the passive evidence.")
    unc = uncertain_edges(graph)
    checks = [("valve", "pressure"), ("coolant", "bearing_temp")]
    st.write(f"**Uncertain edges from passive data:** {', '.join(f'{s} → {t}' for s, t in unc) or 'none'}  ·  "
             f"**Checks of trusted edges:** {', '.join(f'{s} → {t}' for s, t in checks)}")
    if truth is None:
        st.info("Needs the plant simulator (data/truth.pkl) to run tests.")
    elif st.button("Plan and run the experiments", type="primary") or "exp" in st.session_state:
        if "exp" not in st.session_state:
            rec0 = recommend(twin, obs, target=0.20, horizon=HORIZON)
            safe_pt = {rec0["best"]["control"]: rec0["best"]["proposed"]} if rec0["best"] else {}
            out = []
            with st.spinner("Designing tests with the twin and running them on the plant..."):
                for i, (s_, t_) in enumerate(unc + checks):
                    plan = design(twin, obs, s_, t_, safe_pt, seed=i + 1)
                    out.append(analyse(plan, run_on_plant(plan, truth.iloc[-1], seed=i + 1)))
            st.session_state.exp = (safe_pt, out)
        safe_pt, out = st.session_state.exp
        st.caption(f"All tests run at the safe operating point from tab 4 ({safe_pt}). Each test: 12 blocks × 40 min "
                   "(one 8-hour shift), random high/low order, analysed with a drift-adjusted regression.")
        icon = {"rejected": "❌", "explained by known path": "↪️"}
        st.dataframe(pd.DataFrame([{**{"": icon.get(r.verdict, "✅")}, **r.as_dict(),
                                    "safety check": r.plan.reason} for r in out]),
                     hide_index=True, width="stretch")
        pick = st.selectbox("Show test", [f"{r.plan.source} → {r.plan.target}" for r in out])
        r = out[[f"{x.plan.source} → {x.plan.target}" for x in out].index(pick)]
        d = r.data.reset_index(drop=True)
        fig = go.Figure()
        fig.add_scatter(x=d.index, y=d[r.plan.target], name=f"{r.plan.target} ({UNITS[r.plan.target]})",
                        mode="lines")
        for b, g in d[d["block"] >= 0].groupby("block"):
            fig.add_vrect(x0=g.index[0], x1=g.index[-1], line_width=0, opacity=0.12,
                          fillcolor="#E07A2E" if g["level"].iloc[0] == "high" else "#2F6BD0")
        fig.update_layout(height=320, margin=dict(l=10, r=10, t=30, b=10), xaxis_title="minutes",
                          title=f"{pick}: orange = {r.plan.source} high ({r.plan.high:g}), "
                                f"blue = low ({r.plan.low:g}) → {r.verdict}")
        st.plotly_chart(fig, width="stretch")
        st.info("✅ confirmed · ❌ rejected (passive data was fooled) · ↪️ real effect, but fully explained by a "
                "path already in the graph, so no extra edge is added.")


# ------------------------------------------------------- 8. graph over time
@st.cache_resource(show_spinner="Loading the seal-wear scenario...")
def load_drift():
    import pickle
    from causaltwin.ingest import load_plant_data
    d = DATA / "drift"
    if not (d / "dynamic.pkl").exists():
        return None
    dobs, _ = load_plant_data(d / "sensors.csv", d / "events.csv")
    return (dobs, pickle.loads((d / "dynamic.pkl").read_bytes()), pickle.loads((d / "twins.pkl").read_bytes()),
            pd.read_pickle(d / "truth.pkl"), pickle.loads((d / "params.pkl").read_bytes()))


with tabs[7]:
    dr = load_drift()
    if dr is None:
        st.info("Run  python scripts/run_drift.py  to create the seal-wear scenario.")
    else:
        dobs, res, twins, dtruth, dparams = dr
        st.write("**A second plant, 21 days.** On day 12.5 the seal starts to wear (the engine is not told). "
                 "From then on, a hot bearing **really does** cause trips. Can the twin notice that its causal "
                 "picture is out of date, find the new cause, and change its advice?")
        mon = res.monitor.copy()
        mon["day"] = mon["time"].dt.floor("12h")
        g12 = mon.groupby("day").agg(observed=("observed", "sum"), expected=("expected", "sum"),
                                     cusum=("cusum", "max")).reset_index()
        fig = go.Figure()
        fig.add_bar(x=g12["day"], y=g12["observed"], name="trips observed (per 12 h)", marker_color="#8a8f98")
        fig.add_scatter(x=g12["day"], y=g12["expected"], name="trips the twin expected", mode="lines+markers",
                        line=dict(color="#2F6BD0"))
        fig.add_scatter(x=mon["time"], y=mon["cusum"], name="drift evidence (CUSUM)", yaxis="y2",
                        line=dict(color="#E07A2E"))
        wear_t = dobs.index[dparams.wear_at]
        marks = [(wear_t, "true wear start (hidden)", "#8a8f98"), (res.change_point, "change point (estimated)",
                 "#E07A2E"), (res.alarm_time, "drift alarm", "#d64545"),
                 (res.detected_time, "new cause confirmed", "#1f9d74")]
        for t_, label, col in marks:
            if t_ is not None:
                fig.add_vline(x=t_, line_color=col, line_dash="dot")
                fig.add_annotation(x=t_, y=1.02, yref="paper", text=label, showarrow=False,
                                   font=dict(color=col, size=11), textangle=-20)
        fig.update_layout(height=380, margin=dict(l=10, r=10, t=50, b=10),
                          yaxis=dict(title="trips"), yaxis2=dict(title="CUSUM", overlaying="y", side="right"))
        st.plotly_chart(fig, width="stretch")
        cols = st.columns(len(res.versions))
        for c, v in zip(cols, res.versions):
            c.markdown(f"**{v['label']}**  \n{v['time']}  \ntrip causes: **{', '.join(v['trip_causes'])}**")
        old, new = twins["old"], twins["new"]
        tb = true_risk(dtruth, params=dparams, horizon=HORIZON)
        tc = true_risk(dtruth, {"coolant": 90}, params=dparams, horizon=HORIZON)
        ro, rn = old.what_if(dobs, horizon=HORIZON), new.what_if(dobs, horizon=HORIZON)
        co, cn = old.what_if(dobs, {"coolant": 90}, horizon=HORIZON), new.what_if(dobs, {"coolant": 90}, horizon=HORIZON)
        st.dataframe(pd.DataFrame([
            {"": "Trip risk now", "old twin": f"{100 * ro.mean:.0f}%", "updated twin": f"{100 * rn.mean:.0f}%",
             "real plant": f"{100 * tb:.0f}%"},
            {"": "Risk if coolant → 90 L/min", "old twin": f"{100 * co.mean:.0f}%",
             "updated twin": f"{100 * cn.mean:.0f}%", "real plant": f"{100 * tc:.0f}%"},
        ]), hide_index=True, width="stretch")
        st.success("After the wear, cooling the bearing **does** help, and only the updated twin knows it. "
                   "The causal graph is not fixed: CausalTwin keeps it up to date.")
        ev2 = ROOT / "results" / "drift_eval.md"
        if ev2.exists():
            with st.expander("Scored on 6 unseen plants"):
                st.markdown(ev2.read_text(encoding="utf-8"))
