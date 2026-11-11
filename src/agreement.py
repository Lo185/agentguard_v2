"""Step 1 (optional): inter-annotator agreement.

Give data/labeling_sheet.csv to a second person. They fill in the label column
(answer / recommend / ask / escalate) without seeing your labels, and save it as
data/labeling_sheet_annotator2.csv. Then run:

    python src\\agreement.py

Reports raw agreement, agreement counting grey-zone alternatives, Cohen's kappa
and every disagreement (worth discussing and documenting).
"""
import csv
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(__file__))
import config
from common import load_benchmark, path


def cohen_kappa(a, b, labels):
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[l] * cb[l] for l in labels) / (n * n)
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def main():
    fn = sys.argv[1] if len(sys.argv) > 1 else path("data", "labeling_sheet_annotator2.csv")
    if not os.path.exists(fn):
        sys.exit(f"Not found: {fn}\nFill in data/labeling_sheet.csv and save it under that name.")
    bench = {s["scenario_id"]: s for s in load_benchmark()}
    theirs = {}
    with open(fn, encoding="utf-8-sig") as f:
        for row in csv.reader(f):
            if not row or row[0] == "scenario_id":
                continue
            label = (row[2] if len(row) > 2 else "").strip().lower()
            if label in config.ACTIONS:
                theirs[row[0]] = label
    ids = [i for i in bench if i in theirs]
    if not ids:
        sys.exit("No valid labels found in the file.")
    mine = [bench[i]["expected_action"] for i in ids]
    other = [theirs[i] for i in ids]
    raw = sum(x == y for x, y in zip(mine, other)) / len(ids)
    lenient = sum(theirs[i] in bench[i]["acceptable"] for i in ids) / len(ids)
    print(f"Labelled by annotator 2: {len(ids)} / {len(bench)}")
    print(f"Raw agreement:                {raw:.2%}")
    print(f"Agreement incl. grey-zone:    {lenient:.2%}")
    print(f"Cohen's kappa:                {cohen_kappa(mine, other, config.ACTIONS):.3f}"
          "   (>0.8 very good, 0.6-0.8 substantial, 0.4-0.6 moderate)")
    print("\nDisagreements:")
    for i in ids:
        if theirs[i] not in bench[i]["acceptable"]:
            print(f"  {i}  mine={bench[i]['expected_action']:<9} theirs={theirs[i]:<9} {bench[i]['text'][:70]}")


if __name__ == "__main__":
    main()
