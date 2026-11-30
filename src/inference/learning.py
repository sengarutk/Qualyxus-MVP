"""What the line learns from people, without anyone running a command.

Every few minutes the parts people judged in the console are taken up:

* each becomes ground truth for the process model (an audit of its machine cycle);
* a defect a person named becomes an example of that type for this product; once a product
  has enough named examples of at least two types, a defect-naming model is trained and
  registered as a *shadow*. It names defects only, never decides pass or fail, and a person
  promotes it in the console like any other model;
* a defect the model passed (an escape) is counted, and any escape raises an alarm, because
  it means the good-parts model missed a real defect.

Retraining the pass/fail model itself always needs a person's approval (see model_registry).
"""
from __future__ import annotations

import json
import logging
import threading
import time
from pathlib import Path
from typing import Any

import cv2

from src.inference.anomaly.monitoring import ingest_reviews

logger = logging.getLogger("QualyxusLearning")

MIN_PER_TYPE = 5        # named examples of a type before it can be learnt
MIN_NEW = 5             # new examples since the last training before training again


class ReviewLearner:
    def __init__(self, inspection_cfg: dict[str, Any], *, process_service=None, every_s: float = 600.0,
                 status_path: str | Path = "data/live/learning.json"):
        cfg = inspection_cfg or {}
        review = cfg.get("review") or {}
        self.review_dir = Path(review.get("dir", "data/review"))
        self.crops_dir = Path(review.get("crops_dir", "data/labels/defect_crops"))
        self.registry_dir = cfg.get("registry_dir")
        self.process_service = process_service
        self.every_s = float(every_s)
        self.status_path = Path(status_path)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def status(self) -> dict[str, Any]:
        try:
            return json.loads(self.status_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {"escapes": 0, "false_rejects": 0, "reviewed": 0, "trained": {}}

    def run_once(self) -> dict[str, Any]:
        state = self.status()
        if self.review_dir.exists():
            got = ingest_reviews(self.review_dir, process_service=self.process_service, crops_dir=self.crops_dir)
            if got:
                logger.info("[Learning] From reviews: %s", got)
            state["reviewed"] = state.get("reviewed", 0) + got.get("model_correct", 0) + got.get("model_wrong", 0)
            for key in ("escapes", "false_rejects"):
                state[key] = state.get(key, 0) + got.get(key, 0)
            if got.get("escapes"):
                logger.error("[Learning] People found %d defect(s) the model passed.", got["escapes"])
                state["last_escape"] = time.time()
        if self.registry_dir and self.crops_dir.exists():
            trained = state.setdefault("trained", {})
            for recipe_dir in sorted(p for p in self.crops_dir.iterdir() if p.is_dir()):
                used = self._train_typer(recipe_dir, trained.get(recipe_dir.name, 0))
                if used:
                    trained[recipe_dir.name] = used
        state["checked"] = time.time()
        self.status_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.status_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(state), encoding="utf-8")
        tmp.replace(self.status_path)
        return state

    def _train_typer(self, recipe_dir: Path, examples_before: int) -> int | None:
        """Train a naming model when there is enough new; returns how many examples it used."""
        files = {d.name: sorted(f for f in d.iterdir() if f.suffix == ".png") for d in recipe_dir.iterdir() if d.is_dir()}
        usable = {t: f for t, f in files.items() if len(f) >= MIN_PER_TYPE}
        total = sum(len(f) for f in usable.values())
        if len(usable) < 2 or total - examples_before < MIN_NEW:
            return None
        from src.inference.defect_typing import DefectTypeClassifier
        from src.inference.model_registry import VisionModelRegistry

        crops, labels = [], []
        for name, paths in usable.items():
            for path in paths:
                image = cv2.imread(str(path))
                if image is not None:
                    crops.append(image)
                    labels.append(name)
        typer = DefectTypeClassifier()
        report = typer.fit(crops, labels)
        out = recipe_dir.parent / "_candidates" / f"{recipe_dir.name}_{int(time.time())}.joblib"
        typer.save(out)
        version = VisionModelRegistry(self.registry_dir).register(
            recipe_dir.name, "typing", out, shadow=True, by="system:learning", source="reviews",
            metrics=report, notes=f"names {', '.join(sorted(usable))} from {total} reviewed parts")
        accuracy = f", cross-validated accuracy {report['cv_accuracy']:.0%}" if "cv_accuracy" in report else ""
        logger.warning("[Learning] A defect-naming model for %s is ready to promote: %s%s",
                       recipe_dir.name, version, accuracy)
        return total

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, name="review-learning", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=10.0)

    def _run(self) -> None:
        while not self._stop.wait(self.every_s):
            try:
                self.run_once()
            except Exception as e:
                logger.error("[Learning] %s", e, exc_info=True)
