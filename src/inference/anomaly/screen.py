"""Good images that look unlike the others, found before they set the threshold.

With fewer than about 100 good images the reject threshold is the highest good score, so one
unusual image (a different lot, a smudge, a part that was not good after all) can lift it
above most defects: on VisA pcb1, 25 to 100 images caught 0 to 4% of defects for that reason
(reports/benchmark_stage5.md). Each image is scored against a model of all the others
(PatchCore, leave-one-out); one far above the rest is listed for a person to look at.

What to do with one is a person's call, and removing it is no cure for having too few images.
Measured on pcb1 (PatchCore DINOv2-S, leave-one-out, real test set): with 25 images, caught 0%
and rejected 0% of good parts with it, 80% and 20% without it; with 50 images, 4% and 0%
with the three flagged, 72% and 13% without them. They were good parts' real variation; with
so few images no threshold is right. So: remove an image only if the part was not good, and
collect about 100 or more. Nothing is removed automatically.

    python -m src.inference.anomaly.screen --images data/teach/bracket-top --out screen.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

import numpy as np

ROBUST_Z = 5.0          # how far above the typical image, in robust standard deviations


def screen_scores(images: Sequence[np.ndarray], *, candidate: str = "patchcore_dinov2_s", seed: int = 0,
                  device: str | None = None) -> list[float]:
    """Each image's score against a model of all the others, in the order given."""
    from src.inference.anomaly.registry import create_candidate

    detector, _ = create_candidate(candidate, device=device)
    detector.fit(list(images), calibrate_on="leave_one_out", seed=seed)
    order = np.random.default_rng(seed).permutation(len(images))     # the order fit() trains in
    scores = np.empty(len(images))
    scores[order] = detector.last_holdout_scores
    return [float(s) for s in scores]


def unusual(scores: Sequence[float], z: float = ROBUST_Z) -> tuple[list[int], float]:
    """Indices far above the rest (median + z robust sigma), and that limit."""
    s = np.asarray(scores, dtype=float)
    median = float(np.median(s))
    sigma = 1.4826 * float(np.median(np.abs(s - median))) or 1e-9
    limit = median + z * sigma
    return [int(i) for i in np.flatnonzero(s > limit)], limit


def main(argv=None) -> dict:
    from src.inference.anomaly.datasets import _EXT, _read
    from src.system.logs import configure

    configure()
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--images", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--candidate", default="patchcore_dinov2_s")
    parser.add_argument("--memory-fraction", type=float, default=None)
    args = parser.parse_args(argv)
    if args.memory_fraction:
        import torch
        if torch.cuda.is_available():
            torch.cuda.set_per_process_memory_fraction(args.memory_fraction)
    paths = sorted(p for p in Path(args.images).iterdir() if p.suffix.lower() in _EXT)
    if len(paths) < 10:
        parser.error(f"{len(paths)} images: at least 10 are needed")
    scores = screen_scores([_read(p, 512) for p in paths], candidate=args.candidate)
    flagged, limit = unusual(scores)
    report = {"images": len(paths), "limit": round(limit, 6),
              "unusual": [{"file": paths[i].name, "score": round(scores[i], 6)} for i in sorted(flagged, key=lambda i: -scores[i])],
              "scores": {p.name: round(s, 6) for p, s in zip(paths, scores, strict=True)}}
    Path(args.out).write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("images", "limit", "unusual")}, indent=1))
    return report


if __name__ == "__main__":
    main()
