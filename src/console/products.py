"""Products in the console: set one up from its good parts, switch the line to it, follow training.

Setting up a product, as a person does it here:

1. **Teach**: run the product (its parts are "not inspected" until it has a model), start
   collecting, and let good parts pass the cameras; or add images of good parts from files.
   Each camera view keeps its own images, because each face of a part looks different.
2. **Train**: once enough are collected, a model is trained per view on the station. It is a
   *shadow*: it judges nothing yet. How well it did on artificial defects is shown.
3. **Promote** it, with a reason: the line inspects the product from the next part. Until
   then its parts are "not inspected", never passed.

Every step is recorded in the audit trail with who did it and why.
"""
from __future__ import annotations

import base64
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from src.console.errors import ActionError
from src.operations.jobs import GUARANTEED_TEACH, MIN_TEACH, JobQueue, train_candidates
from src.operations.line_control import (MAX_TEACH, PRODUCT_NAME, control_path, model_recipes, read_control,
                                         teach_images, write_control)

MAX_UPLOAD_BYTES = 25 * 1024 * 1024


class ProductActions:
    """Mixed into ConsoleActions, which provides these."""

    cfg: dict[str, Any]
    data: Any
    registry_dir: str | None

    def _reason(self, reason: str) -> str:
        raise NotImplementedError

    def _record(self, person, what: str, target: str, reason: str, **details) -> None:
        raise NotImplementedError

    # ------------------------------------------------------------ settings
    @property
    def teach_dir(self) -> Path:
        return Path((self.cfg.get("inspection") or {}).get("teach_dir", "data/teach"))

    @property
    def control_file(self) -> Path:
        return control_path(self.data.status_path)

    @property
    def job_queue(self) -> JobQueue:
        return JobQueue((self.cfg.get("jobs") or {}).get("dir", "data/jobs"))

    @property
    def views(self) -> list[str]:
        return sorted({str(c["model_view"]) for c in (self.cfg.get("cameras") or [])
                       if c.get("model_view") and c.get("enabled", True)})

    def _product(self, name: str) -> str:
        name = (name or "").strip()
        if not PRODUCT_NAME.match(name):
            raise ActionError("A product name is letters, digits, '_' or '.', up to 48 characters")
        return name

    # ------------------------------------------------------------ read
    def products(self) -> dict[str, Any]:
        control = read_control(self.control_file)
        inspection = self.cfg.get("inspection") or {}
        registry = None
        if self.registry_dir and Path(self.registry_dir).exists():
            from src.inference.model_registry import VisionModelRegistry
            registry = VisionModelRegistry(self.registry_dir)
        names: set[str] = set()
        views = self.views
        suffixes = tuple(f"-{v}" for v in views)
        def product_of(recipe: str) -> str:
            return next((recipe[: -len(s)] for s in suffixes if recipe.endswith(s)), recipe)
        if registry is not None:
            names |= {product_of(r) for r in registry.recipes()}
        if self.teach_dir.is_dir():
            names |= {product_of(d.name) for d in self.teach_dir.iterdir() if d.is_dir()}
        default = inspection.get("recipe", "default")
        names |= {default} | ({control["product"]} if control.get("product") else set())
        names |= {str(c["recipe"]) for c in (self.cfg.get("cameras") or []) if c.get("recipe")}
        configured = {r for r, spec in (inspection.get("recipes") or {}).items() if (spec or {}).get("anomaly_model")}
        names |= {product_of(r) for r in configured}
        if (control.get("teach") or {}).get("product"):
            names.add(control["teach"]["product"])
        running = control.get("product") or default
        jobs = self.job_queue.jobs(100)
        out = []
        for name in sorted(n for n in names if PRODUCT_NAME.match(n)):
            parts = []
            for recipe in model_recipes(name, views):
                manifest = registry.manifest(recipe, "anomaly") if registry is not None else {"versions": {}}
                shadow = manifest["versions"].get(manifest.get("shadow") or "", {})
                job = next((j for j in jobs if j["kind"] == "train" and j["params"].get("model_recipe") == recipe), None)
                parts.append({"recipe": recipe, "view": recipe[len(name) + 1:] if recipe != name else None,
                              "images": len(teach_images(self.teach_dir, recipe)),
                              # A model set in the configuration (not the registry) is active too.
                              "active": manifest.get("active") or ("configured" if recipe in configured or (
                                  recipe == default and inspection.get("anomaly_model")) else None),
                              "shadow": manifest.get("shadow"),
                              "shadow_metrics": shadow.get("metrics"),
                              "job": _job_view(job, self.job_queue) if job else None})
            teach = control.get("teach") if (control.get("teach") or {}).get("product") == name else None
            out.append({"name": name, "running": name == running, "views": parts,
                        "ready": all(p["active"] for p in parts),
                        "teaching": {"target": teach.get("target"), "by": teach.get("by"), "since": teach.get("ts"),
                                     "collecting": name == running} if teach else None})
        return {"products": out, "running": running, "machine_names_product": bool(inspection.get("recipe_from_scalar")),
                "changed": {k: control.get(k) for k in ("by", "reason", "ts")} if control.get("product") else None,
                "min_images": MIN_TEACH, "guaranteed_images": GUARANTEED_TEACH, "views": views,
                "jobs": [_job_view(j, self.job_queue) for j in jobs[:12]]}

    # ------------------------------------------------------------ change
    def _write(self, person, change: dict[str, Any]) -> dict[str, Any]:
        state = {**read_control(self.control_file), **change, "by": person[0], "ts": time.time()}
        write_control(self.control_file, state)
        return state

    def run_product(self, person, name: str, reason: str) -> dict[str, Any]:
        name, reason = self._product(name), self._reason(reason)
        if (self.cfg.get("inspection") or {}).get("recipe_from_scalar"):
            raise ActionError("The machine names the product on this line; change it on the machine")
        listed = {p["name"]: p for p in self.products()["products"]}
        if name not in listed:
            raise ActionError(f"There is no product called {name}")
        self._record(person, "changeover", name, reason, ready=listed[name]["ready"])
        self._write(person, {"product": name, "reason": reason})
        return {"ok": True, "ready": listed[name]["ready"]}

    def teach(self, person, name: str, target: int, reason: str) -> dict[str, Any]:
        name, reason = self._product(name), self._reason(reason)
        if not MIN_TEACH <= int(target) <= MAX_TEACH:
            raise ActionError(f"Collect between {MIN_TEACH} and {MAX_TEACH} good parts per view")
        self._record(person, "teach_start", name, reason, parts_per_view=int(target))
        self._write(person, {"teach": {"product": name, "target": int(target), "by": person[0], "ts": time.time()}})
        return {"ok": True}

    def stop_teaching(self, person, reason: str) -> dict[str, Any]:
        reason = self._reason(reason)
        teach = read_control(self.control_file).get("teach")
        if not teach:
            raise ActionError("Nothing is being taught")
        self._record(person, "teach_stop", teach.get("product", ""), reason)
        self._write(person, {"teach": None})
        return {"ok": True}

    def add_images(self, person, name: str, view: str | None, images: list[str], reason: str) -> dict[str, Any]:
        """Good-part images from a file, as base64; each is decoded and checked before it is kept."""
        name, reason = self._product(name), self._reason(reason)
        recipe = f"{name}-{view}" if view else name
        if recipe not in model_recipes(name, self.views):
            raise ActionError(f"This station has no view called {view}" if view else
                                   f"Say which view these show: {', '.join(self.views)}")
        if sum(len(i) for i in images) * 3 // 4 > MAX_UPLOAD_BYTES:
            raise ActionError("Send at most 25 MB at a time")
        decoded = []
        for i, data in enumerate(images):
            try:
                raw = base64.b64decode(data.split(",", 1)[-1], validate=True)
                img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
            except (ValueError, cv2.error):
                img = None
            if img is None or min(img.shape[:2]) < 32:
                raise ActionError(f"Image {i + 1} is not a readable picture")
            decoded.append(img)
        folder = self.teach_dir / recipe
        if len(teach_images(self.teach_dir, recipe)) + len(decoded) > MAX_TEACH:
            raise ActionError(f"At most {MAX_TEACH} images per view")
        self._record(person, "teach_images", recipe, reason, images=len(decoded))
        folder.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%Y%m%d_%H%M%S")
        for i, img in enumerate(decoded):
            cv2.imwrite(str(folder / f"{stamp}_upload_{i:04d}.png"), img)
        return {"ok": True, "images": len(teach_images(self.teach_dir, recipe))}

    def train(self, person, name: str, reason: str) -> dict[str, Any]:
        name, reason = self._product(name), self._reason(reason)
        queued = []
        for recipe in model_recipes(name, self.views):
            n = len(teach_images(self.teach_dir, recipe))
            if n < MIN_TEACH:
                raise ActionError(f"{recipe} has {n} good images; at least {MIN_TEACH} are needed "
                                       f"({GUARANTEED_TEACH} for the false-reject limit to hold)")
            if self.job_queue.active_for("train", "model_recipe", recipe):
                raise ActionError(f"{recipe} is already being trained")
        self._record(person, "train_request", name, reason)
        for recipe in model_recipes(name, self.views):
            n = len(teach_images(self.teach_dir, recipe))
            queued.append(self.job_queue.submit("train", {
                "product": name, "model_recipe": recipe, "images_dir": str(self.teach_dir / recipe), "images": n,
                "candidates": train_candidates(n), "screen": True}, by=person[0], reason=reason)["id"])
        return {"ok": True, "jobs": queued}

    def teach_image(self, recipe: str, name: str) -> Path | None:
        if not PRODUCT_NAME.match(recipe.split("-")[0]) or "/" in name or "\\" in name or name.startswith("."):
            return None
        path = (self.teach_dir / recipe / name).resolve()
        inside = path.parent.parent == self.teach_dir.resolve() and path.suffix.lower() in (".png", ".jpg", ".jpeg", ".bmp")
        return path if inside and path.is_file() else None

    def remove_images(self, person, recipe: str, files: list[str], reason: str) -> dict[str, Any] | None:
        """Take out images of parts that were not good after all. They are moved aside, not deleted."""
        reason = self._reason(reason)
        paths = [self.teach_image(recipe, f) for f in files]
        if not paths or any(p is None for p in paths):
            return None
        self._record(person, "teach_images_removed", recipe, reason, files=files[:50])
        aside = self.teach_dir / "_removed" / recipe
        aside.mkdir(parents=True, exist_ok=True)
        for path in paths:
            path.rename(aside / path.name)
        return {"ok": True, "images": len(teach_images(self.teach_dir, recipe))}

    def recalibrate(self, person, recipe: str, reason: str) -> dict[str, Any] | None:
        """Set the active model's threshold again on the line's own recent good parts (a shadow to promote)."""
        reason = self._reason(reason)
        if not self.registry_dir or recipe not in self._registry_recipes():
            return None
        if self.job_queue.active_for("recalibrate", "recipe", recipe):
            raise ActionError(f"{recipe} is already being recalibrated")
        self._record(person, "recalibrate_request", recipe, reason)
        return {"ok": True, "job": self.job_queue.submit("recalibrate", {"recipe": recipe}, by=person[0], reason=reason)["id"]}

    def _registry_recipes(self) -> list[str]:
        from src.inference.model_registry import VisionModelRegistry
        return VisionModelRegistry(self.registry_dir).recipes() if Path(self.registry_dir).exists() else []

    def cancel_job(self, person, job_id: str, reason: str) -> dict[str, Any] | None:
        reason = self._reason(reason)
        if self.job_queue.get(job_id) is None:
            return None
        self._record(person, "job_cancel", job_id, reason)
        try:
            self.job_queue.cancel(job_id, person[0])
        except ValueError as e:
            raise ActionError(str(e)) from e
        return {"ok": True}


def _job_view(job: dict[str, Any], queue: JobQueue) -> dict[str, Any]:
    tail = queue.log_tail(job["id"], 3) if job["status"] in ("running", "failed") else []
    return {k: job.get(k) for k in ("id", "kind", "status", "by", "created", "started", "finished", "error", "result")} | {
        "what": job["params"].get("model_recipe") or job["params"].get("recipe"), "log": tail}
