"""How much warning before a defect can the machine data give? A study on the simulator.

    python scripts/early_warning_study.py --seeds 11,23,37

Runs the simulated machine with no corrections, trains on the first half, and counts the
defect episodes (a defect after 10 good parts) that were flagged one cycle and up to five
cycles ahead, with the alarm level set so that 5% of quiet cycles raise it. Compared:

* now:     a model trained on "is this cycle defective" (what the product uses);
* next 10: a model trained on "a defect within the next 10 cycles";
* oracle:  the simulator's hidden defect probability, the ceiling for any model.

Result on 2026-11-30 (seeds 11, 23, 37, 125 episodes): one cycle ahead now 33, next 10 53,
oracle 68. In the closed loop (scripts/simulate_closed_loop.py), where repairs and setting
changes keep moving the process, the next-10 model gave no gain and broke its alarm budget,
so the product does not use it.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.process.features import CycleFeatureExtractor  # noqa: E402
from src.process.risk_model import _make_classifier, _matrix  # noqa: E402
from src.process.simulator import InjectionMoldingSimulator  # noqa: E402


def simulate(seed: int, n: int):
    sim, extractor = InjectionMoldingSimulator(seed=seed), CycleFeatureExtractor()
    rows, defects, truth = [], [], []
    for _ in range(n):
        cycle, outcome = sim.next_cycle()
        rows.append({"features": extractor.extract(cycle)})
        defects.append(outcome.is_defective)
        truth.append(max(outcome.probabilities.values()))
    return _matrix(rows, sorted(rows[0]["features"])), np.array(defects), np.array(truth)


def warned(score: np.ndarray, defects: np.ndarray, start: int, rate: float) -> tuple[int, int, int]:
    near = np.zeros(len(defects), bool)
    for f in np.where(defects)[0]:
        near[max(0, f - 20):f + 1] = True
    quiet = [i for i in range(start, len(defects)) if not near[i]]
    level = np.quantile(score[quiet], 1 - rate)
    episodes = [i for i in range(max(start, 10), len(defects)) if defects[i] and not defects[i - 10:i].any()]
    return (len(episodes), sum(score[i - 1] >= level for i in episodes),
            sum((score[i - 5:i] >= level).any() for i in episodes))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--seeds", default="11,23,37")
    parser.add_argument("--cycles", type=int, default=6000)
    parser.add_argument("--rate", type=float, default=0.05)
    args = parser.parse_args()
    totals: dict[str, list[int]] = {}
    for seed in (int(s) for s in args.seeds.split(",")):
        X, defects, truth = simulate(seed, args.cycles)
        split = args.cycles // 2
        ahead = np.array([defects[i:i + 11].any() for i in range(len(defects))])
        scores = {"now": _make_classifier(0).fit(X[:split], defects[:split]).predict_proba(X)[:, 1],
                  "next 10": _make_classifier(0).fit(X[:split], ahead[:split]).predict_proba(X)[:, 1],
                  "oracle": truth}
        for name, score in scores.items():
            result = warned(score, defects, split, args.rate)
            totals.setdefault(name, [0, 0, 0])
            totals[name] = [a + b for a, b in zip(totals[name], result, strict=True)]
            print(f"seed {seed} {name:8s} episodes {result[0]}: one cycle ahead {result[1]}, within five {result[2]}")
    for name, (episodes, one, five) in totals.items():
        print(f"all      {name:8s} episodes {episodes}: one cycle ahead {one} ({one / episodes:.0%}), within five {five}")


if __name__ == "__main__":
    main()
