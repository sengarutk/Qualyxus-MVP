"""Model-health monitoring and the human review queue.

A good-parts-only model is only as good as its picture of "normal". A moved camera, a
new light, a dirty lens or a new material lot shifts every score; the line keeps running
while the model silently drifts into rejecting good parts or missing bad ones. Two signals
catch this without any labels:

* score drift, both ways - the median normalized score of recently *passed* parts versus the
  level seen on held-out good parts at calibration time. Too high means imaging changed; too
  low means the model may no longer be seeing the part, and would pass anything;
* reject-rate excess - the observed reject rate versus what the process normally produces,
  tested with a one-sided binomial test so a single bad hour is not an alarm.

Parts whose score falls in an uncertainty band around the threshold are saved, with a
sidecar JSON, to a review queue. Reviewed labels become audits (ground truth for the
process model and the false-reject/escape KPIs) and tagged crops for defect typing.
"""
from __future__ import annotations

import collections
import json
import logging
import math
import threading
import time
import uuid
from pathlib import Path
from typing import Any

import cv2
import numpy as np

logger = logging.getLogger("QualyxusModelHealth")


def _binomial_sf(k: int, n: int, p: float) -> float:
    """P(X >= k) for X ~ Binomial(n, p) (exact, small n)."""
    if k <= 0:
        return 1.0
    return float(sum(math.comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(k, n + 1)))


class ModelHealthMonitor:
    def __init__(self, *, calibration: dict[str, Any] | None, threshold: float | None, window: int = 300,
                 drift_ratio: float = 1.5, expected_reject_rate: float = 0.05, alpha: float = 1e-3):
        calibration = calibration or {}
        baseline = calibration.get("holdout_mean")
        self.baseline_normalized = float(baseline) / threshold if baseline and threshold else None
        self.window = int(window)
        self.drift_ratio = float(drift_ratio)
        self.expected_reject_rate = float(expected_reject_rate)
        self.alpha = float(alpha)
        self._passed = collections.deque(maxlen=self.window)
        self._verdicts = collections.deque(maxlen=self.window)
        self._lock = threading.Lock()
        self._last_alert = 0.0

    def update(self, normalized_score: float | None, failed: bool) -> dict[str, Any]:
        with self._lock:
            self._verdicts.append(bool(failed))
            if normalized_score is not None and not failed:
                self._passed.append(float(normalized_score))
            return self._status()

    def _status(self) -> dict[str, Any]:
        n = len(self._verdicts)
        rejects = int(sum(self._verdicts))
        status: dict[str, Any] = {"parts": n, "reject_rate": round(rejects / n, 4) if n else None,
                                  "score_drift": None, "alerts": []}
        if self.baseline_normalized and len(self._passed) >= 30:
            ratio = float(np.median(self._passed)) / self.baseline_normalized
            status["score_drift"] = round(ratio, 3)
            if ratio > self.drift_ratio:
                status["alerts"].append(
                    f"Passed-part scores are {ratio:.2f}x the calibration level: imaging conditions changed "
                    "(camera position, lighting, lens, material). Re-validate or recalibrate the model.")
            elif ratio < 1.0 / self.drift_ratio:
                status["alerts"].append(
                    f"Passed-part scores are only {ratio:.2f}x the calibration level: the model may be blind "
                    "(blurred, covered or frozen image, wrong lighting). Check the camera, and prove with a known bad "
                    "part that it still rejects.")
        if n >= 50:
            p_value = _binomial_sf(rejects, n, self.expected_reject_rate)
            status["reject_rate_p_value"] = round(p_value, 6)
            if p_value < self.alpha:
                status["alerts"].append(
                    f"Reject rate {rejects / n:.1%} is far above the expected {self.expected_reject_rate:.1%} "
                    f"(p={p_value:.1e}): a real process problem or a stale model - check the review queue.")
        now = time.time()
        if status["alerts"] and now - self._last_alert > 300:
            self._last_alert = now
            for alert in status["alerts"]:
                logger.warning("[ModelHealth] %s", alert)
        return status


def _shrink(image: np.ndarray, long_side: int = 1600) -> np.ndarray:
    scale = long_side / max(image.shape[:2])
    return cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1.0 else image


class ReviewQueue:
    """Borderline parts saved for operator review (active learning)."""

    def __init__(self, directory: str | Path, *, band: tuple[float, float] = (0.8, 1.25), max_items: int = 5000,
                 max_gb: float | None = None):
        self.directory = Path(directory)
        self.band = (float(band[0]), float(band[1]))
        self.max_items = int(max_items)
        self.max_bytes = None if max_gb is None else int(max_gb * 1e9)
        self._full_logged: set[str] = set()
        self._count: dict[str, tuple[int, int, float]] = {}

    def should_review(self, normalized_score: float | None) -> bool:
        return normalized_score is not None and self.band[0] <= normalized_score <= self.band[1]

    def add(self, camera_id: str, image: np.ndarray, *, normalized_score: float | None, verdict: str,
            cycle_id: str | None = None, event_id: str | None = None, overlay: np.ndarray | None = None,
            bbox: tuple[int, int, int, int] | None = None, predicted_type: str | None = None,
            image_sha: str | None = None, recipe: str | None = None) -> Path | None:
        target = self.directory / camera_id
        target.mkdir(parents=True, exist_ok=True)
        # Nothing waiting for a person is thrown away to make room: the queue says it is full.
        items, size = self._usage(target)
        if items >= self.max_items or self.max_bytes is not None and size >= self.max_bytes:
            if camera_id not in self._full_logged:
                self._full_logged.add(camera_id)
                logger.error("[Review] The review queue of %s is full: label or remove parts in %s.", camera_id, target)
            return None
        self._full_logged.discard(camera_id)
        item_id = f"{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}"
        if not cv2.imwrite(str(target / f"{item_id}.png"), image, [cv2.IMWRITE_PNG_COMPRESSION, 1]):
            (target / f"{item_id}.png").unlink(missing_ok=True)
            raise OSError(f"could not write {target / item_id}.png (disk full?)")
        if overlay is not None:
            cv2.imwrite(str(target / f"{item_id}_overlay.jpg"), _shrink(overlay))
        meta = {"id": item_id, "camera_id": camera_id, "ts": time.time(), "normalized_score": normalized_score,
                "model_verdict": verdict, "cycle_id": cycle_id, "event_id": event_id,
                "bbox": list(bbox) if bbox else None, "predicted_type": predicted_type,
                "image_sha": image_sha, "recipe": recipe,
                "review": {"verdict": None, "defect_type": None, "reviewer": None}}
        path = target / f"{item_id}.json"
        path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        self._count[str(target)] = (items + 1, size + sum(f.stat().st_size for f in target.glob(f"{item_id}*")),
                                    self._count[str(target)][2])
        return path

    def _usage(self, target: Path) -> tuple[int, int]:
        """(items, bytes) in a camera's queue. Counted by hand; looked up again every few minutes."""
        known = self._count.get(str(target))
        if known is None or time.monotonic() - known[2] > 300.0:
            files = list(target.iterdir())
            known = (sum(f.suffix == ".json" for f in files), sum(f.stat().st_size for f in files), time.monotonic())
            self._count[str(target)] = known
        return known[0], known[1]


def defect_crop(image: np.ndarray, bbox, pad: float = 0.25) -> np.ndarray:
    """The defect with some of its surroundings; the whole image when the model gave no box."""
    if not bbox:
        return image
    x1, y1, x2, y2 = (int(v) for v in bbox)
    h, w = image.shape[:2]
    px, py = int((x2 - x1) * pad) + 8, int((y2 - y1) * pad) + 8
    crop = image[max(0, y1 - py):min(h, y2 + py), max(0, x1 - px):min(w, x2 + px)]
    return crop if crop.size else image


def ingest_reviews(directory: str | Path, *, process_service=None, crops_dir: str | Path | None = None) -> dict[str, int]:
    """Turn reviewed queue items into audits (process ground truth) and typing crops.

    Crops go to ``crops_dir/<recipe>/<defect type>/``, cut around the model's box, so each
    product's types are learnt from its own parts. Safe to run again: an item is used once.
    """
    stats: collections.Counter = collections.Counter()
    for meta_path in sorted(Path(directory).rglob("*.json")):
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        review = meta.get("review") or {}
        verdict = review.get("verdict")
        if verdict not in ("pass", "fail") or meta.get("ingested"):
            continue
        if process_service is not None and meta.get("cycle_id"):
            process_service.record_audit(meta["cycle_id"], verdict, defect_type=review.get("defect_type"),
                                         auditor=f"review:{review.get('reviewer') or 'operator'}")
            stats["audits"] += 1
        if crops_dir and verdict == "fail" and review.get("defect_type"):
            img = cv2.imread(str(meta_path.with_suffix(".png")))
            if img is not None:
                out = Path(crops_dir) / _safe_name(meta.get("recipe") or "default") / _safe_name(review["defect_type"])
                out.mkdir(parents=True, exist_ok=True)
                if cv2.imwrite(str(out / f"{meta['id']}.png"), defect_crop(img, meta.get("bbox"))):
                    stats["typing_crops"] += 1
        right = verdict == meta.get("model_verdict")
        stats[f"model_{'correct' if right else 'wrong'}"] += 1
        if not right:
            stats["escapes" if verdict == "fail" else "false_rejects"] += 1
        meta["ingested"] = time.time()
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return dict(stats)


def _safe_name(text: str) -> str:
    return "".join(c if c.isalnum() or c in "-_" else "_" for c in str(text).strip().lower())[:60] or "unnamed"
