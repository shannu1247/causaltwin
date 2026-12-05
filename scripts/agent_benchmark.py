"""Measure token usage and end-to-end latency for 3 representative agent scenarios.

Usage:  python scripts/agent_benchmark.py
Writes results/agent_benchmark.json and results/agent_benchmark.md
"""
import json
import sys
import time
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

from causaltwin.agent import Investigator, TwinSession  # noqa: E402
from causaltwin.pipeline import build_twin  # noqa: E402

SCENARIOS = {
    "Root cause (why?)": "The bearing is running hot. Is that why the line might trip?",
    "What-if": "What happens to the trip risk if I open the valve to 75%?",
    "Smallest fix": "What is the smallest safe change to get the trip risk under 20%? Which levers won't help?",
}

if __name__ == "__main__":
    obs, _, _, twin, _ = build_twin(ROOT / "data")
    inv = Investigator(TwinSession(obs, twin))
    rows = []
    for name, q in SCENARIOS.items():
        t = time.perf_counter()
        r = inv.ask(q)
        r["scenario"] = name
        rows.append(r)
        print(f"{name}: {r['tokens']['total_tokens']} tokens, {r['latency_s']} s, tools={r['tools_used']}")
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    (out / "agent_benchmark.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    md = ["| Scenario | Tools called | LLM calls | Input tokens | Output tokens | Total | End-to-end latency |",
          "|---|---|---|---|---|---|---|"]
    for r in rows:
        md.append(f"| {r['scenario']} | {', '.join(r['tools_used'])} | {r['llm_calls']} | "
                  f"{r['tokens']['input_tokens']} | {r['tokens']['output_tokens']} | {r['tokens']['total_tokens']} | "
                  f"{r['latency_s']} s |")
    (out / "agent_benchmark.md").write_text(f"Model: {rows[0]['model']} (Groq)\n\n" + "\n".join(md) + "\n",
                                            encoding="utf-8")
    print("\n".join(md))
