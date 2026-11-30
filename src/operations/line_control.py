"""Which product the line is making, and which product is being taught.

The console writes ``line_control.json`` (beside the station's status file) after recording
who changed it and why; the station follows it within a few seconds. Two things can be set:

* **product**: every camera inspects this product from now on (a changeover). The models of
  the new product judge the next part; a product without a model gives "not inspected",
  never a pass.
* **teach**: collect images of this product's good parts, ``target`` per camera view, for a
  first model. Only parts a camera saw cleanly (no imaging fault, no defect seen while in
  view) are kept. Teaching never changes a verdict.

When the machine names the product itself (``inspection.recipe_from_scalar``), changeover from
the console is refused: two sources of truth for the product would be worse than one.
"""
from __future__ import annotations

import json
import logging
import os
import re
import threading
import time
import uuid
from pathlib import Path
from typing import Any

import cv2
import numpy as np

logger = logging.getLogger("QualyxusLineControl")

PRODUCT_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.]{0,47}$")     # no "-": that joins a product to its view
IMAGE_EXT = (".png", ".jpg", ".jpeg", ".bmp")
MAX_TEACH = 5000


def control_path(status_path: str | Path) -> Path:
    return Path(status_path).with_name("line_control.json")


def read_control(path: str | Path) -> dict[str, Any]:
    try:
        state = json.loads(Path(path).read_text(encoding="utf-8"))
        return state if isinstance(state, dict) else {}
    except (OSError, ValueError):
        return {}


def write_control(path: str | Path, state: dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(state, indent=2), encoding="utf-8")
    tmp.replace(path)


def teach_images(teach_dir: str | Path, model_recipe: str) -> list[Path]:
    folder = Path(teach_dir) / model_recipe
    if not folder.is_dir():
        return []
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGE_EXT)


def model_recipes(product: str, views: set[str] | list[str]) -> list[str]:
    """The model names of a product: one per camera view, or the product itself."""
    return [f"{product}-{v}" for v in sorted(set(views))] if views else [product]


class LineFollower:
    """The station's side: apply the console's product, and keep taught images."""

    def __init__(self, path: str | Path, camera_manager, *, teach_dir: str | Path = "data/teach", every_s: float = 2.0):
        self.path = Path(path)
        self.cameras = camera_manager
        self.teach_dir = Path(teach_dir)
        self.every_s = float(every_s)
        self._mtime: float | None = None
        self._state: dict[str, Any] = {}
        self._applied: str | None = None
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    # ------------------------------------------------------------ product
    def poll(self) -> None:
        try:
            mtime = self.path.stat().st_mtime
        except OSError:
            return
        if mtime == self._mtime:
            return
        self._mtime = mtime
        state = read_control(self.path)
        with self._lock:
            self._state = state
        product = state.get("product")
        if product and product != self._applied:
            if getattr(self.cameras, "recipe_from_scalar", None):
                logger.error("[Line] The machine names the product here; ignoring the console's '%s'", product)
            elif not PRODUCT_NAME.match(str(product)):
                logger.error("[Line] Ignoring an invalid product name: %r", product)
            else:
                for camera_id in self._camera_ids():
                    self.cameras.set_recipe(camera_id, str(product))
                logger.warning("[Line] Changeover: now inspecting '%s' (by %s: %s)", product,
                               state.get("by", "?"), state.get("reason", ""))
                self._applied = str(product)

    def _camera_ids(self) -> list[str]:
        return [str(c["id"]) for c in (self.cameras.raw_config.get("cameras") or [])
                if c.get("id") is not None and c.get("enabled", True)]

    # ------------------------------------------------------------ teaching
    def teaching(self, model_recipe: str) -> dict[str, Any] | None:
        with self._lock:
            teach = self._state.get("teach") or None
        if not teach or not teach.get("product"):
            return None
        product = str(teach["product"])
        views = set((getattr(self.cameras, "_model_views", None) or {}).values())
        return teach if model_recipe in model_recipes(product, views) or model_recipe == product else None

    def offer(self, model_recipe: str, frame: np.ndarray, camera_id: str) -> bool:
        """Keep this cleanly seen part for the product being taught; True when it was kept."""
        teach = self.teaching(model_recipe)
        if teach is None:
            return False
        target = min(int(teach.get("target") or 0), MAX_TEACH)
        folder = self.teach_dir / model_recipe
        if len(teach_images(self.teach_dir, model_recipe)) >= target:
            return False
        folder.mkdir(parents=True, exist_ok=True)
        name = folder / f"{time.strftime('%Y%m%d_%H%M%S')}_{camera_id}_{uuid.uuid4().hex[:8]}.png"   # never overwrites
        if not cv2.imwrite(str(name), frame):
            logger.error("[Line] Could not store a taught image for %s", model_recipe)
            return False
        return True

    # ------------------------------------------------------------ thread
    def start(self) -> None:
        self.poll()
        self._thread = threading.Thread(target=self._run, name="line-control", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)

    def _run(self) -> None:
        while not self._stop.wait(self.every_s):
            try:
                self.poll()
            except Exception as e:
                logger.error("[Line] %s", e, exc_info=True)
