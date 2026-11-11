"""Small shared helpers: JSONL I/O, path handling, resumable batch runs."""
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
OUT = os.path.join(ROOT, "outputs")


def path(*parts):
    p = os.path.join(ROOT, *parts)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    return p


def read_jsonl(p):
    if not os.path.exists(p):
        return []
    with open(p, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(p, rows):
    with open(p, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def load_benchmark(split=None):
    rows = read_jsonl(os.path.join(DATA, "benchmark.jsonl"))
    if not rows:
        sys.exit("data/benchmark.jsonl not found. Run: python src\\build_benchmark.py")
    return [r for r in rows if split is None or r["split"] == split]


def run_batch(jobs, out_path, decide_fn):
    """Run jobs and append results to out_path, skipping jobs already done.

    Each job is a dict with a unique "key". Safe to stop (Ctrl+C) and restart.
    """
    done = {r["key"] for r in read_jsonl(out_path)}
    todo = [j for j in jobs if j["key"] not in done]
    print(f"{len(jobs) - len(todo)} runs already done, {len(todo)} to go -> {os.path.relpath(out_path, ROOT)}")
    t0 = time.time()
    with open(out_path, "a", encoding="utf-8") as f:
        for i, job in enumerate(todo, 1):
            result = decide_fn(job)
            f.write(json.dumps({**job["record"], **result, "key": job["key"]}, ensure_ascii=False) + "\n")
            f.flush()
            if i % 10 == 0 or i == len(todo):
                rate = (time.time() - t0) / i
                print(f"  {i}/{len(todo)}  ({rate:.1f}s per run, ~{rate * (len(todo) - i) / 60:.0f} min left)")
