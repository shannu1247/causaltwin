"""Investigator Agent: plain-English questions -> causal engine tools -> answer.

The LLM only (1) decides which tools to call and (2) explains their output.
Every number in an answer comes from a tool. The causal maths never runs
inside the LLM. Token usage and latency are recorded for every question.
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field

import networkx as nx
import pandas as pd
from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import tool

from .baseline import future_trip
from .recommend import recommend
from .scm import CausalTwin
from .simulator import CONTROL_BOUNDS, CONTROLS, TARGET, UNITS

SYSTEM_PROMPT = """You are CausalTwin's investigator for an industrial pump line.
You answer an operator's questions about WHY the line may trip and WHAT to change.

Rules:
- Use the tools. Every number you state must come from a tool result in this conversation.
- Separate correlation from causation: a sensor that moves with failures is not a cause
  unless the causal graph has a path from it to `failure`.
- Always give the uncertainty (the 90% range) next to a risk number.
- Never add explanations a tool did not give. Use the tools' own conclusions
  (e.g. `direct_drivers`, `meets_target_safely_upper_90`) instead of re-deriving them.
- Only call something "correlated" if a tool reports its correlation; say the number.
- Recommend the smallest safe change from `recommend_fix`; mention levers with no effect.
  Costs are relative cost points (see `cost_units`), not percentages.
- Be short and plain: 3-8 sentences or a small list. No jargon without a one-line meaning."""


@dataclass
class TwinSession:
    obs: pd.DataFrame
    twin: CausalTwin
    horizon: int = 60
    log: list = field(default_factory=list)

    def nx_graph(self, min_conf: float = 0.5) -> nx.DiGraph:
        g = nx.DiGraph()
        g.add_nodes_from(self.twin.graph.variables)
        for e in self.twin.graph.edges:
            if e.confidence >= min_conf:
                g.add_edge(e.source, e.target, strength=e.strength, confidence=e.confidence)
        return g


def make_tools(s: TwinSession):
    @tool
    def get_plant_status() -> str:
        """Current readings, how unusual each is, and the predicted trip risk for the next hour."""
        now = s.obs.iloc[-1]
        mean, sd = s.obs.mean(), s.obs.std()
        r = s.twin.what_if(s.obs, horizon=s.horizon)
        readings = {c: {"value": round(float(now[c]), 2), "unit": UNITS[c],
                        "z_score_vs_history": round(float((now[c] - mean[c]) / sd[c]), 2)}
                    for c in s.obs.columns if c != TARGET}
        return json.dumps({"time": str(s.obs.index[-1]), "trip_risk_next_hour": r.as_dict(),
                           "readings": readings})

    @tool
    def get_causal_graph() -> str:
        """The discovered cause->effect graph: direct causes of a trip, all upstream
        causes, and edges that are uncertain (low stability)."""
        g = s.nx_graph()
        anc = nx.ancestors(g, TARGET)
        edges = [{"from": e.source, "to": e.target, "lags_min": e.lags, "strength": round(e.strength, 3),
                  "confidence": e.confidence} for e in s.twin.graph.edges]
        return json.dumps({"direct_causes_of_failure": sorted(g.predecessors(TARGET)),
                           "all_upstream_causes_of_failure": sorted(anc),
                           "NOT_causes_of_failure": sorted(set(g.nodes) - anc - {TARGET}),
                           "edges": edges, "note": "edges with confidence < 0.5 are uncertain and not used"})

    @tool
    def explain_variable(name: str) -> str:
        """Is this variable a CAUSE of trips or only correlated? Gives causal paths and the raw correlation."""
        if name not in s.obs.columns:
            return json.dumps({"error": f"unknown variable; choose from {list(s.obs.columns)}"})
        g = s.nx_graph()
        corr = float(s.obs[name].corr(future_trip(s.obs, s.horizon)))
        paths = list(nx.all_simple_paths(g, name, TARGET)) if name != TARGET else []
        now, mean, sd = s.obs.iloc[-1], s.obs.mean(), s.obs.std()
        drivers = []
        for p in sorted(g.predecessors(name)):
            sign = g.edges[p, name]["strength"]
            z = float((now[p] - mean[p]) / sd[p])
            pushes = "up" if (sign > 0) == (z > 0) else "down"
            drivers.append({"cause": p, "effect": "more " + p + (" raises " if sign > 0 else " lowers ") + name,
                            "cause_now_vs_normal": f"{'above' if z > 0 else 'below'} normal ({z:+.1f} sd)",
                            "so_currently_pushes_" + name: pushes})
        return json.dumps({"variable": name, "correlation_with_trip_in_next_hour": round(corr, 3),
                           "is_cause_of_failure": bool(paths), "causal_paths_to_failure": paths,
                           "direct_drivers": drivers,
                           "is_operator_setpoint": name in CONTROLS})

    @tool
    def what_if(control: str, new_value: float, target_risk: float = 0.20) -> str:
        """Simulate setting an operator setpoint (speed_sp, valve, coolant) to new_value now and holding it.
        Returns trip risk for the next hour before/after with 90% ranges, and whether target_risk is met."""
        if control not in CONTROLS:
            return json.dumps({"error": f"only setpoints can be changed: {CONTROLS}"})
        lo, hi = CONTROL_BOUNDS[control]
        v = min(max(float(new_value), lo), hi)
        base = s.twin.what_if(s.obs, horizon=s.horizon)
        r = s.twin.what_if(s.obs, {control: v}, horizon=s.horizon)
        return json.dumps({"control": control, "from": round(float(s.obs[control].iloc[-1]), 2), "to": v,
                           "unit": UNITS[control], "clipped_to_safe_limits": v != float(new_value),
                           "risk_before": base.as_dict(), "risk_after": r.as_dict(),
                           "change_in_risk_pts": round(100 * (r.mean - base.mean), 1),
                           "target_risk": target_risk,
                           "meets_target_on_average": r.mean <= target_risk,
                           "meets_target_safely_upper_90": r.hi <= target_risk})

    @tool
    def recommend_fix(target_risk: float = 0.20) -> str:
        """Smallest, cheapest setpoint change that brings next-hour trip risk below target_risk
        (safe mode: the upper 90% bound must be below target). Lists every lever."""
        return json.dumps(recommend(s.twin, s.obs, target=float(target_risk), horizon=s.horizon))

    return [get_plant_status, get_causal_graph, explain_variable, what_if, recommend_fix]


class Investigator:
    def __init__(self, session: TwinSession, model: str | None = None):
        load_dotenv()
        from langchain_groq import ChatGroq
        from langgraph.prebuilt import create_react_agent

        self.model_name = model or os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
        llm = ChatGroq(model=self.model_name, temperature=0)
        self.session = session
        self.agent = create_react_agent(llm, make_tools(session), prompt=SYSTEM_PROMPT)

    def ask(self, question: str) -> dict:
        t = time.perf_counter()
        out = self.agent.invoke({"messages": [HumanMessage(question)]}, {"recursion_limit": 16})
        latency = time.perf_counter() - t
        msgs = out["messages"]
        usage = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
        llm_calls = 0
        for m in msgs:
            if isinstance(m, AIMessage) and m.usage_metadata:
                llm_calls += 1
                for k in usage:
                    usage[k] += int(m.usage_metadata.get(k, 0))
        tools_used = [m.name for m in msgs if isinstance(m, ToolMessage)]
        rec = {"question": question, "answer": msgs[-1].content, "tools_used": tools_used,
               "llm_calls": llm_calls, "tokens": usage, "latency_s": round(latency, 2),
               "model": self.model_name}
        self.session.log.append(rec)
        return rec
