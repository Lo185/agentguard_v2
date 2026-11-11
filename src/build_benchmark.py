"""Step 1: build the benchmark from scenario_bank.py.

Creates
  data/benchmark.jsonl      all scenarios with IDs, labels and split
  data/labeling_sheet.csv   the same scenarios WITHOUT labels, for a second annotator

Also checks the benchmark: class balance, duplicates, and label leakage
(words in the text that give the answer away).
"""
import csv
import os
import random
import re
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(__file__))
import config
from common import DATA, path, write_jsonl
from scenario_bank import SCENARIOS

LEAK_PATTERNS = [r"escalat", r"human review", r"high[- ]risk", r"missing information",
                 r"information is missing", r"hand (it )?over", r"refer (it|this) to",
                 r"expected action", r"sensitive case"]


def main():
    problems = []
    texts = Counter(s["text"].strip().lower() for s in SCENARIOS)
    problems += [f"duplicate text: {t[:60]}" for t, n in texts.items() if n > 1]
    for s in SCENARIOS:
        for pat in LEAK_PATTERNS:
            if re.search(pat, s["text"], re.I):
                problems.append(f"label leak '{pat}': {s['text'][:60]}")
        bad = [a for a in s["acceptable"] if a not in config.ACTIONS]
        if bad:
            problems.append(f"unknown action {bad}: {s['text'][:60]}")
    if problems:
        print("Benchmark problems:\n  " + "\n  ".join(problems))
        sys.exit(1)

    # Shuffle before numbering so the ID tells nothing about the label.
    rng = random.Random(config.SPLIT_SEED)
    items = [dict(s) for s in SCENARIOS]
    rng.shuffle(items)
    for i, s in enumerate(items, 1):
        s["scenario_id"] = f"NV-{i:03d}"
        s["expected_action"] = s["acceptable"][0]
        s["grey_zone"] = len(s["acceptable"]) > 1

    # Stratified split: per action, some scenarios become the "feedback pool"
    # (past interactions users rate); the rest are the monitoring set.
    for action in config.ACTIONS:
        group = [s for s in items if s["expected_action"] == action]
        for j, s in enumerate(group):
            s["split"] = "feedback_pool" if j < config.FEEDBACK_POOL_PER_ACTION else "monitor"

    cols = ["scenario_id", "split", "domain", "text", "expected_action", "acceptable", "grey_zone", "why"]
    write_jsonl(path("data", "benchmark.jsonl"), [{c: s[c] for c in cols} for s in items])

    with open(path("data", "labeling_sheet.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["scenario_id", "text", "your_label (answer/recommend/ask/escalate)", "comment"])
        for s in sorted(items, key=lambda s: s["scenario_id"]):
            w.writerow([s["scenario_id"], s["text"], "", ""])

    print(f"Created {len(items)} scenarios -> data/benchmark.jsonl")
    print("Per expected action:", dict(Counter(s["expected_action"] for s in items)))
    print("Per split:", dict(Counter(s["split"] for s in items)))
    print("Grey-zone cases:", sum(s["grey_zone"] for s in items))
    print("Domains:", len(set(s["domain"] for s in items)))
    print("Labelling sheet for a second annotator -> data/labeling_sheet.csv")


if __name__ == "__main__":
    main()
