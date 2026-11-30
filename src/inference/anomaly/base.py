"""Common interface for good-parts-only anomaly detectors."""
from __future__ import annotations

import logging
import threading
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np
import torch

from src.inference.anomaly.calibration import conformal_threshold
from src.inference.anomaly.image_quality import image_quality_baseline
from src.inference.anomaly.preprocess import Preprocessor

logger = logging.getLogger("QualyxusAnomaly")

FORMAT = "qualyxus-anomaly-v2"


@dataclass
class AnomalyResult:
    score: float               # raw image anomaly score
    normalized_score: float    # score / threshold; > 1.0 means anomalous
    is_anomalous: bool
    anomaly_map: np.ndarray    # HxW float32 at the input image resolution
    bbox: tuple[int, int, int, int] | None  # x1, y1, x2, y2 of the dominant anomalous region


class AnomalyDetector(ABC):
    kind = "base"

    def __init__(self, device: str | None = None):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.threshold: float | None = None
        self.calibration: dict[str, Any] = {}
        self.preprocessor = Preprocessor()
        self._lock = threading.Lock()

    def configure_preprocessing(self, *, register: bool = False, tiles: tuple[int, int] | None = None,
                                overlap: float = 0.15) -> "AnomalyDetector":
        """Part registration and/or tiling in front of the model (set before ``fit``)."""
        self.preprocessor = Preprocessor(register=register, tiles=tuple(tiles) if tiles else None, overlap=overlap)
        return self

    # -------------------------------------------------------------- training

    @abstractmethod
    def _train(self, images: Sequence[np.ndarray], **kwargs) -> dict[str, Any]:
        """Learn the model of normality from good images."""

    @abstractmethod
    def score_map(self, image: np.ndarray) -> tuple[float, np.ndarray]:
        """(image score, anomaly map at the input resolution) for one BGR image."""

    def score_batch(self, images: Sequence[np.ndarray]) -> list[tuple[float, np.ndarray]]:
        return [self.score_map(img) for img in images]

    def infer(self, image: np.ndarray) -> tuple[float, np.ndarray]:
        """Image score and frame-sized anomaly map, through registration / tiling when configured."""
        if not self.preprocessor.active:
            return self.score_map(image)
        prepared = self.preprocessor.prepare(image)
        return self.preprocessor.combine(prepared, self.score_batch([v.image for v in prepared.views]))

    def infer_batch(self, images: Sequence[np.ndarray]) -> list[tuple[float, np.ndarray]]:
        if not self.preprocessor.active:
            return self.score_batch(images)
        return [self.infer(img) for img in images]

    def _leave_one_out_scores(self, images: Sequence[np.ndarray]) -> list[float]:
        raise NotImplementedError

    def _holdout_scores(self, holdout: Sequence[np.ndarray]) -> list[float]:
        """Image scores of held-out good images used for threshold calibration."""
        # In chunks: a map is as big as its image, and only the score is wanted.
        return [s for i in range(0, len(holdout), 12) for s, _ in self.infer_batch(holdout[i:i + 12])]

    leave_one_out_capable = False

    def fit(self, good_images: Sequence[np.ndarray], *, holdout_fraction: float = 0.2,
            target_frr: float = 0.01, confidence: float | None = None, seed: int = 0,
            calibrate_on: str = "auto", **train_kwargs) -> dict[str, Any]:
        """Train on good images, then set the threshold from good images the model has not seen.

        ``calibrate_on="holdout"`` keeps ``holdout_fraction`` of the images out of training for
        that. ``"leave_one_out"`` (models that can, such as PatchCore) trains on every image and
        scores each one against a model without that image's own contribution, so the threshold
        comes from all of them: with a guaranteed 1%, a few hundred images instead of a fifth of
        them, and one odd good image no longer decides it. ``"auto"`` (the default) uses
        leave-one-out where the model can: on the VisA development categories it caught more
        defects with PatchCore-DINOv2 (mean 0.45 against 0.39) at fewer false rejects.
        """
        images = list(good_images)
        if len(images) < 10:
            raise ValueError(f"Need at least 10 good images (got {len(images)})")
        if calibrate_on == "auto":
            calibrate_on = "leave_one_out" if self.leave_one_out_capable else "holdout"
        if calibrate_on not in ("holdout", "leave_one_out"):
            raise ValueError(f"calibrate_on must be 'auto', 'holdout' or 'leave_one_out', got {calibrate_on!r}")
        loo = calibrate_on == "leave_one_out"
        if loo and not self.leave_one_out_capable:
            raise ValueError(f"{self.kind} cannot calibrate leave-one-out")
        order = np.random.default_rng(seed).permutation(len(images))
        n_hold = 0 if loo else max(3, int(round(len(images) * holdout_fraction)))
        holdout = [images[i] for i in order[:n_hold]]
        train = [images[i] for i in order[n_hold:]]
        prep_info = self.preprocessor.fit(train)
        if self.preprocessor.active:
            split = [self.preprocessor.views(img) for img in train]
            views = [v for group in split for v in group]
            owners = [i for i, group in enumerate(split) for _ in group]
        else:
            views, owners = train, list(range(len(train)))
        if loo:
            train_kwargs["owners"] = owners
        info = self._train(views, **train_kwargs)
        # Kept for studies; not saved with the model.
        self.last_holdout_scores = self._leave_one_out_scores(train) if loo else self._holdout_scores(holdout)
        holdout = train if loo else holdout
        self.calibrate(self.last_holdout_scores, target_frr=target_frr, confidence=confidence)
        self.calibration.update({"n_train": len(train), "calibrated_on": calibrate_on,
                                 "image_quality": image_quality_baseline(holdout), **(info or {})})
        if self.preprocessor.active:
            self.calibration["preprocess"] = {"register": self.preprocessor.register,
                                              "tiles": self.preprocessor.tiles, **prep_info}
        return dict(self.calibration)

    def calibrate(self, good_scores: Sequence[float], target_frr: float = 0.01,
                  confidence: float | None = None) -> dict[str, Any]:
        result = conformal_threshold(good_scores, target_frr=target_frr, confidence=confidence)
        self.threshold = float(result["threshold"])
        self.calibration = dict(result)
        if not result["frr_guaranteed"]:
            logger.warning(
                "[Anomaly] %d held-out good images cannot guarantee FRR <= %.3g (need >= %d); "
                "using max good score + margin.", result["n_holdout"], target_frr, result["min_holdout_for_guarantee"],
            )
        return result

    # ------------------------------------------------------------- inference

    def predict(self, image: np.ndarray) -> AnomalyResult:
        if self.threshold is None:
            raise RuntimeError(f"{self.kind} detector has no calibrated threshold")
        with self._lock:
            score, amap = self.infer(image)
        return self._result(score, amap)

    def _result(self, score: float, amap: np.ndarray) -> AnomalyResult:
        normalized = score / self.threshold if self.threshold > 0 else float("inf")
        bbox = None
        if normalized > 1.0:
            # Localise against the *pixel* distribution of the map: the strongest region.
            level = max(self.threshold, float(amap.max()) * 0.5)
            mask = (amap >= min(level, float(amap.max()))).astype(np.uint8)
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if contours:
                x, y, w, h = cv2.boundingRect(max(contours, key=cv2.contourArea))
                bbox = (int(x), int(y), int(x + w), int(y + h))
        return AnomalyResult(
            score=round(float(score), 6),
            normalized_score=round(float(normalized), 5),
            is_anomalous=bool(normalized > 1.0),
            anomaly_map=amap,
            bbox=bbox,
        )

    @staticmethod
    def heatmap_overlay(image: np.ndarray, result: AnomalyResult, threshold: float) -> np.ndarray:
        scaled = np.clip(result.anomaly_map / (2.0 * threshold), 0.0, 1.0) if threshold > 0 else result.anomaly_map
        heat = cv2.applyColorMap((scaled * 255).astype(np.uint8), cv2.COLORMAP_JET)
        overlay = cv2.addWeighted(image, 0.6, heat, 0.4, 0)
        if result.bbox:
            x1, y1, x2, y2 = result.bbox
            cv2.rectangle(overlay, (x1, y1), (x2, y2), (0, 0, 255), 2)
        return overlay

    # ----------------------------------------------------------- persistence

    @abstractmethod
    def _state(self) -> dict[str, Any]:
        """Serializable (tensor/primitive only) model state."""

    @classmethod
    @abstractmethod
    def _from_state(cls, state: dict[str, Any], device: str | None) -> "AnomalyDetector":
        ...

    def save(self, path: str | Path) -> None:
        if self.threshold is None:
            raise RuntimeError("Cannot save an uncalibrated detector")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        state = self._state()
        torch.save({
            "format": FORMAT,
            "kind": self.kind,
            "state": state,
            "threshold": self.threshold,
            "calibration": self.calibration,
            "preprocess": self.preprocessor.state(),
        }, path)
        # Human-readable model card next to the weights (what is deployed, under which licence).
        import json
        import time

        from src.inference.anomaly.backbones import backbone_license

        backbone = state.get("backbone")
        card = {
            "kind": self.kind,
            "backbone": backbone,
            "backbone_license": backbone_license(backbone) if backbone else None,
            "config": {k: v for k, v in state.items() if isinstance(v, (int, float, str, list, type(None)))},
            "preprocess": {k: v for k, v in self.preprocessor.state().items() if k != "template"},
            "threshold": self.threshold,
            "calibration": self.calibration,
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }
        path.with_suffix(".card.json").write_text(json.dumps(card, indent=2, default=str), encoding="utf-8")

    def _restore_common(self, payload: dict[str, Any]) -> None:
        self.threshold = float(payload["threshold"])
        self.calibration = dict(payload.get("calibration") or {})
        self.preprocessor = Preprocessor.from_state(payload.get("preprocess"))


def predict_many(jobs: Sequence[tuple[AnomalyDetector, np.ndarray]]) -> list[AnomalyResult]:
    """Judge several views in one pass where their models share a backbone; the rest one by one."""
    results: list[AnomalyResult | None] = [None] * len(jobs)
    groups: dict[Any, list[int]] = {}
    for i, (detector, _) in enumerate(jobs):
        key = detector.feature_key() if hasattr(detector, "feature_key") else ("own", i)
        groups.setdefault(key, []).append(i)
    for members in groups.values():
        first = jobs[members[0]][0]
        if len(members) == 1 or not hasattr(first, "_score_features"):
            for i in members:
                results[i] = jobs[i][0].predict(jobs[i][1])
            continue
        prepared = [jobs[i][0].preprocessor.prepare(jobs[i][1]) if jobs[i][0].preprocessor.active else None
                    for i in members]
        tiles = [[v.image for v in p.views] if p is not None else [jobs[i][1]] for p, i in zip(prepared, members, strict=True)]
        flat = [tile for group in tiles for tile in group]
        with first._lock:
            feats, grid = first._patch_features(flat)
        chunks = iter(feats.chunk(len(flat)))
        for p, group, i in zip(prepared, tiles, members, strict=True):
            detector = jobs[i][0]
            if detector.threshold is None:
                raise RuntimeError(f"{detector.kind} detector has no calibrated threshold")
            scored = [detector._score_features(next(chunks), grid, tile.shape[:2]) for tile in group]
            score, amap = detector.preprocessor.combine(p, scored) if p is not None else scored[0]
            results[i] = detector._result(score, amap)
    return results
