"""How much catch rate does the threshold cost? Reads the benchmark's saved scores.

    python scripts/calibration_study.py reports/benchmarks

A good-parts-only model must set its reject threshold from good images alone. With 1%
false rejects promised, the k-th smallest of n held-out good scores is used,
k = ceil((n + 1) * 0.99): with 145 images that is the largest one, so one unusual good image
lowers the catch rate for every defect.

For each run this prints the catch rate now, and an estimate of what it would be with many
more calibration images: the threshold at the 99th percentile of all good scores we have
(held-out and test). That estimate uses the test good images, so it is a ceiling to aim for,
not a result.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np


def main(folder: str) -> None:
    rows = []
    for path in sorted(Path(folder).glob("*.json")):
        r = json.loads(path.read_text())
        scores = r.get("scores") or {}
        if not scores.get("holdout"):
            continue
        test, labels = np.asarray(scores["test"]), np.asarray(scores["test_labels"])
        goods = np.concatenate([np.asarray(scores["holdout"]), test[labels == 0]])
        ceiling = float(np.quantile(goods, 0.99))
        rows.append((r["dataset"], r["candidate"], len(scores["holdout"]), r["calibrated_recall"], r["calibrated_frr"],
                     float(np.mean(test[labels == 1] > ceiling)), float(np.mean(test[labels == 0] > ceiling))))
    print("| run | held-out goods | catch now | false rejects now | catch with many goods (est.) | false rejects (est.) |")
    print("|---|---|---|---|---|---|")
    for d, c, n, now, frr, est, est_frr in rows:
        print(f"| {d} {c} | {n} | {now:.2f} | {frr:.3f} | {est:.2f} | {est_frr:.3f} |")
    if rows:
        print(f"\nMean catch now {np.mean([r[3] for r in rows]):.2f}; with many good images (est.) "
              f"{np.mean([r[5] for r in rows]):.2f} over {len(rows)} runs.")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "reports/benchmarks")
