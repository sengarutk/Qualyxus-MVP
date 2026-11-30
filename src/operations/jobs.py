"""Long jobs asked for in the console, run on the station one at a time.

* ``train``: a first model for one camera view of a product, from its taught good images. The
  candidates are tried on part of the images with artificial defects, the best is trained on
  all of them, and it is registered as a **shadow**: it judges nothing until a person promotes
  it in the console. Which candidates are tried depends on how many good images there are,
  from the stage 5 measurements (reports/benchmark_stage5.md): PatchCore calibrates on every
  image; Dinomaly holds a fifth back, so it is only tried with enough for that fifth to bound
  the false-reject rate.
* ``retrain``: an approved retraining request (model_registry ``retrain``). Approved requests
  are queued here automatically, so approving in the console is enough.

Each job runs in its own process, at low priority and with a cap on GPU memory, so the live
inspection keeps its share. Its output goes to ``<id>.log``; its state to ``<id>.json``.
"""
from __future__ import annotations

import json
import logging
import os
import signal
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Any

logger = logging.getLogger("QualyxusJobs")

KINDS = ("train", "retrain", "recalibrate")
MIN_TEACH = 30            # fewer good images than this cannot make a useful model (stage 5, C8)
GUARANTEED_TEACH = 100    # below this the false-reject target cannot be promised
DINOMALY_TEACH = 500      # a fifth of this is enough held back to bound 1%


def train_candidates(n_images: int) -> list[str]:
    return ["patchcore_dinov2_s", "dinomaly_dinov2reg_b"] if n_images >= DINOMALY_TEACH else ["patchcore_dinov2_s"]


def _atomic(path: Path, data: dict[str, Any]) -> None:
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")
    tmp.replace(path)


class JobQueue:
    def __init__(self, root: str | Path = "data/jobs"):
        self.root = Path(root)

    def submit(self, kind: str, params: dict[str, Any], *, by: str, reason: str = "") -> dict[str, Any]:
        if kind not in KINDS:
            raise ValueError(f"unknown job kind {kind!r}")
        self.root.mkdir(parents=True, exist_ok=True)
        job = {"id": f"{time.strftime('%Y%m%d%H%M%S')}-{uuid.uuid4().hex[:6]}", "kind": kind, "params": params,
               "by": by, "reason": reason, "status": "queued", "created": time.time()}
        _atomic(self.root / f"{job['id']}.json", job)
        return job

    def get(self, job_id: str) -> dict[str, Any] | None:
        if not job_id.replace("-", "").isalnum():
            return None
        try:
            return json.loads((self.root / f"{job_id}.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None

    def save(self, job: dict[str, Any]) -> None:
        _atomic(self.root / f"{job['id']}.json", job)

    def jobs(self, limit: int = 50) -> list[dict[str, Any]]:
        out = []
        for path in sorted(self.root.glob("*.json"), reverse=True)[: limit * 2]:
            try:
                job = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if isinstance(job, dict) and "id" in job and "kind" in job:
                out.append(job)
        return sorted(out, key=lambda j: j.get("created", 0), reverse=True)[:limit]

    def log_tail(self, job_id: str, lines: int = 12) -> list[str]:
        try:
            text = (self.root / f"{job_id}.log").read_text(encoding="utf-8", errors="replace")
        except OSError:
            return []
        return [ln[-240:] for ln in text.replace("\r", "\n").splitlines() if ln.strip()][-lines:]

    def cancel(self, job_id: str, by: str) -> dict[str, Any]:
        job = self.get(job_id)
        if job is None:
            raise KeyError(job_id)
        if job["status"] == "queued":
            job.update(status="cancelled", finished=time.time(), cancelled_by=by)
        elif job["status"] == "running":
            job["cancel_requested_by"] = by
        else:
            raise ValueError(f"this job is already {job['status']}")
        self.save(job)
        return job

    def active_for(self, kind: str, key: str, value: Any) -> dict[str, Any] | None:
        return next((j for j in self.jobs(200) if j["kind"] == kind and j["status"] in ("queued", "running")
                     and j["params"].get(key) == value), None)


class JobWorker:
    def __init__(self, queue: JobQueue, *, registry_dir: str | None, every_s: float = 5.0,
                 gpu_fraction: float = 0.5, work_dir: str | Path = "models/anomaly/candidates",
                 python: str = sys.executable):
        self.queue = queue
        self.registry_dir = registry_dir
        self.every_s = float(every_s)
        self.gpu_fraction = float(gpu_fraction)
        self.work_dir = Path(work_dir)
        self.python = python
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._proc: subprocess.Popen | None = None

    # ------------------------------------------------------------ one pass
    def recover(self) -> None:
        """A job that was running when the station stopped did not finish."""
        for job in self.queue.jobs(200):
            if job["status"] == "running":
                job.update(status="failed", finished=time.time(), error="the station stopped while it ran")
                self.queue.save(job)

    def queue_approved_retraining(self) -> None:
        if not self.registry_dir or not Path(self.registry_dir).exists():
            return
        from src.inference.model_registry import VisionModelRegistry

        for request in VisionModelRegistry(self.registry_dir).requests("approved"):
            ran = any(j["kind"] == "retrain" and j["params"].get("request_id") == request["id"]
                      and j["status"] in ("queued", "running", "done") for j in self.queue.jobs(200))
            if not ran:
                self.queue.submit("retrain", {"request_id": request["id"], "recipe": request["recipe"]},
                                  by=request.get("decided_by") or "system", reason="approved in the console")

    def run_once(self) -> dict[str, Any] | None:
        self.queue_approved_retraining()
        waiting = [j for j in self.queue.jobs(200) if j["status"] == "queued"]
        if not waiting:
            return None
        job = min(waiting, key=lambda j: j["created"])
        return self.run(job)

    def _commands(self, job: dict[str, Any], report: Path, model: Path) -> list[list[str]]:
        commands = [self._command(job, report, model)]
        if job["kind"] == "train" and job["params"].get("screen"):     # first, the images that look unlike the rest
            commands.insert(0, [self.python, "-m", "src.inference.anomaly.screen", "--images",
                                str(job["params"]["images_dir"]), "--out", str(self.queue.root / f"{job['id']}.screen.json"),
                                "--memory-fraction", str(self.gpu_fraction)])
        return commands

    def _command(self, job: dict[str, Any], report: Path, model: Path) -> list[str]:
        p = job["params"]
        if job["kind"] == "train":
            return [self.python, "-m", "src.inference.anomaly.benchmark", "--good-dir", str(p["images_dir"]),
                    "--candidates", ",".join(p["candidates"]), "--select", "--save-best", str(model),
                    "--calibrate-on", "auto", "--memory-fraction", str(self.gpu_fraction), "--out", str(report)]
        if job["kind"] == "recalibrate":
            return [self.python, "-m", "src.inference.model_registry", "--root", str(self.registry_dir), "recalibrate",
                    str(p["recipe"]), "--by", str(job["by"])]
        return [self.python, "-m", "src.inference.model_registry", "--root", str(self.registry_dir), "retrain",
                str(p["request_id"])]

    def run(self, job: dict[str, Any]) -> dict[str, Any]:
        self.work_dir.mkdir(parents=True, exist_ok=True)
        report = self.queue.root / f"{job['id']}.report.json"
        model = self.work_dir / f"{job['params'].get('model_recipe') or job['params'].get('recipe', 'model')}_{job['id']}.pt"
        commands = self._commands(job, report, model)
        job.update(status="running", started=time.time())
        self.queue.save(job)
        env = {**os.environ, "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True", "PYTHONUNBUFFERED": "1"}
        logger.warning("[Jobs] %s %s for %s started", job["kind"], job["id"], job["by"])
        code: int | None = 0
        with open(self.queue.root / f"{job['id']}.log", "ab") as log:
            for command in commands:
                code = self._run_one(job, command, log, env)
                if code != 0 or job.get("cancelled_by"):
                    break
        job = {**(self.queue.get(job["id"]) or job), **{k: v for k, v in job.items() if k == "cancelled_by"}}
        job["finished"], job["returncode"] = time.time(), code
        if job.get("cancelled_by"):
            job["status"] = "cancelled"
        elif code != 0:
            tail = self.queue.log_tail(job["id"], 40)
            job.update(status="failed", error=next((ln for ln in reversed(tail) if "Error" in ln), tail[-1] if tail else
                                                   f"exit code {code}"))
        else:
            try:
                job["result"] = self._finish(job, report, model)
                job["status"] = "done"
            except Exception as e:
                job.update(status="failed", error=str(e))
        self.queue.save(job)
        logger.warning("[Jobs] %s %s %s", job["kind"], job["id"], job["status"])
        return job

    def _run_one(self, job: dict[str, Any], command: list[str], log, env: dict[str, str]) -> int:
        self._proc = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=env,
                                      preexec_fn=lambda: os.nice(10) if hasattr(os, "nice") else None)
        code = None
        while code is None:
            try:
                code = self._proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                current = self.queue.get(job["id"]) or {}
                if current.get("cancel_requested_by") or self._stop.is_set():
                    self._proc.send_signal(signal.SIGTERM)
                    try:
                        code = self._proc.wait(timeout=20)
                    except subprocess.TimeoutExpired:
                        self._proc.kill()
                        code = self._proc.wait()
                    job["cancelled_by"] = current.get("cancel_requested_by") or "station stopping"
        self._proc = None
        return int(code)

    def _finish(self, job: dict[str, Any], report: Path, model: Path) -> dict[str, Any]:
        if job["kind"] in ("retrain", "recalibrate"):
            return {"note": f"registered as a shadow model by the {job['kind']}"}
        if not model.exists():
            raise RuntimeError("training finished without saving a model")
        rep = json.loads(report.read_text(encoding="utf-8"))
        chosen = next(iter(rep.get("selected", {}).values()), None)
        metrics: dict[str, Any] = next((r for r in rep.get("results", []) if r.get("candidate") == chosen), {})
        keep = ("image_auroc", "frr_at_recall_99", "calibrated_recall", "calibrated_frr", "latency_ms_mean")
        summary = {"candidate": chosen, "images": job["params"].get("images"),
                   **{k: metrics.get(k) for k in keep}, "checked_on": "artificial defects on held-back good images"}
        screened = self.queue.root / f"{job['id']}.screen.json"
        if screened.exists():
            found = json.loads(screened.read_text(encoding="utf-8"))
            summary["unusual"] = [u["file"] for u in found.get("unusual", [])][:24]
        if not self.registry_dir:
            return {**summary, "model": str(model), "note": "no registry: install the model by hand"}
        from src.inference.model_registry import VisionModelRegistry

        version = VisionModelRegistry(self.registry_dir).register(
            job["params"]["model_recipe"], "anomaly", model, shadow=True, by=job["by"], source=f"job:{job['id']}",
            metrics=summary, notes=f"first model from {job['params'].get('images')} taught good parts ({chosen})")
        return {**summary, "version": version}

    # ------------------------------------------------------------ thread
    def start(self) -> None:
        self.recover()
        self._thread = threading.Thread(target=self._run, name="jobs", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=30.0)

    def _run(self) -> None:
        while not self._stop.wait(self.every_s):
            try:
                self.run_once()
            except Exception as e:
                logger.error("[Jobs] %s", e, exc_info=True)
