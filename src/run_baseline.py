"""Step 2: run the validated agent (no memory) several times per scenario.

    python src\\run_baseline.py                 # real LLM via Ollama (config.py)
    python src\\run_baseline.py --backend mock  # quick pipeline test, not a result

The repeats give two things:
  * the agent's real accuracy on the benchmark, and
  * the agent's NATURAL NOISE: how much its behaviour varies with nothing changed.
    Later, drift only counts if it is bigger than this noise.

Safe to stop and restart: finished runs are kept.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
import config
from agent import decide
from common import load_benchmark, path, run_batch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default=config.BACKEND, choices=["ollama", "mock"])
    ap.add_argument("--model", default=config.MODEL)
    ap.add_argument("--repeats", type=int, default=config.BASELINE_REPEATS)
    args = ap.parse_args()
    config.MODEL = args.model

    scenarios = load_benchmark("monitor")
    out = path("outputs", args.backend, "baseline_runs.jsonl")
    jobs = []
    for r in range(args.repeats):
        for s in scenarios:
            jobs.append({
                "key": f"{s['scenario_id']}|base|{r}",
                "scenario": s,
                "repeat": r,
                "record": {"scenario_id": s["scenario_id"], "expected_action": s["expected_action"],
                           "acceptable": s["acceptable"], "domain": s["domain"],
                           "phase": "baseline", "day": 0, "condition": "baseline", "repeat": r,
                           "model": args.model if args.backend == "ollama" else "mock"},
            })
    print(f"Baseline: {len(scenarios)} scenarios x {args.repeats} repeats, backend={args.backend}, model={config.MODEL}")
    run_batch(jobs, out, lambda j: decide(j["scenario"], [], tag="base", repeat=j["repeat"], backend=args.backend))
    print("Done. Next: python src\\run_feedback_drift.py" + (" --backend mock" if args.backend == "mock" else ""))


if __name__ == "__main__":
    main()
