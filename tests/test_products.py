"""Stage 6: setting up a product, changeover and training from the console."""
from __future__ import annotations

import base64
import json
import sys

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from src.console.server import create_app
from src.inference.model_registry import VisionModelRegistry
from src.operations.auth import UserStore
from src.operations.jobs import JobQueue, JobWorker, train_candidates
from src.operations.line_control import LineFollower, control_path, read_control, write_control

PASSWORD = "long enough password"
HEADERS = {"X-Qualyxus": "1"}


class Cameras:
    def __init__(self, views=None, from_scalar=None):
        self.raw_config = {"cameras": [{"id": "top"}, {"id": "side"}, {"id": "off", "enabled": False}]}
        self._model_views = views or {}
        self.recipe_from_scalar = from_scalar
        self.set = {}

    def set_recipe(self, camera_id, recipe):
        self.set[camera_id] = recipe


def _png(seed=0, size=64):
    img = np.random.default_rng(seed).integers(0, 255, (size, size, 3), dtype=np.uint8)
    return "data:image/png;base64," + base64.b64encode(cv2.imencode(".png", img)[1].tobytes()).decode()


def test_station_follows_the_console_product(tmp_path):
    path, cams = control_path(tmp_path / "status.json"), Cameras()
    follower = LineFollower(path, cams, teach_dir=tmp_path / "teach")
    follower.poll()
    assert cams.set == {}
    write_control(path, {"product": "bracket", "by": "ravi", "reason": "order 42"})
    follower.poll()
    assert cams.set == {"top": "bracket", "side": "bracket"}         # disabled cameras are left alone
    cams.set.clear()
    follower.poll()
    assert cams.set == {}                                             # applied once, not every poll
    machine = Cameras(from_scalar="mold_id")
    write_control(path, {"product": "other"})
    LineFollower(path, machine).poll()
    assert machine.set == {}                                          # the machine names the product here
    write_control(path, {"product": "../etc"})
    bad = Cameras()
    LineFollower(path, bad).poll()
    assert bad.set == {}


def test_teaching_keeps_parts_of_the_taught_product_per_view_up_to_the_target(tmp_path):
    path = control_path(tmp_path / "status.json")
    follower = LineFollower(path, Cameras(views={"top": "top", "side": "side"}), teach_dir=tmp_path / "teach")
    frame = np.zeros((40, 40, 3), np.uint8)
    assert not follower.offer("bracket-top", frame, "top")             # nothing is being taught
    write_control(path, {"teach": {"product": "bracket", "target": 2}})
    follower.poll()
    assert not follower.offer("housing-top", frame, "top")             # another product
    assert follower.offer("bracket-top", frame, "top") and follower.offer("bracket-top", frame, "top")
    assert not follower.offer("bracket-top", frame, "top")             # target reached
    assert follower.offer("bracket-side", frame, "side")
    assert len(list((tmp_path / "teach" / "bracket-top").glob("*.png"))) == 2


@pytest.fixture
def site(tmp_path):
    cfg = {"inspection": {"registry_dir": str(tmp_path / "reg"), "teach_dir": str(tmp_path / "teach"),
                          "audit": {"dir": str(tmp_path / "audit"), "key_file": str(tmp_path / "audit.key")}},
           "jobs": {"dir": str(tmp_path / "jobs")},
           "console": {"users_file": str(tmp_path / "users.json"), "status_path": str(tmp_path / "status.json")},
           "cameras": [{"id": "top"}]}
    users = UserStore(tmp_path / "users.json")
    for name, role in (("asha", "QA"), ("ravi", "maintenance"), ("om", "operator")):
        users.add(name, PASSWORD, role)
    app = create_app(cfg)

    def client(name=None):
        c = TestClient(app, headers=HEADERS)
        if name:
            assert c.post("/api/login", json={"name": name, "password": PASSWORD}).status_code == 200
        return c
    return cfg, tmp_path, client


def _audit(tmp_path):
    return [json.loads(x)["what"] for f in sorted((tmp_path / "audit").glob("*.jsonl")) for x in f.read_text().splitlines()]


def test_a_product_is_set_up_and_run_from_the_console(site):
    cfg, tmp_path, client = site
    qa, setter, operator = client("asha"), client("ravi"), client("om")
    assert operator.post("/api/products/bracket/teach", json={"target": 60, "reason": "new part"}).status_code == 403
    assert qa.post("/api/products/bracket/teach", json={"target": 60, "reason": ""}).status_code == 409   # no reason
    assert qa.post("/api/products/bad-name/teach", json={"target": 60, "reason": "new"}).status_code == 409
    assert qa.post("/api/products/bracket/teach", json={"target": 5, "reason": "new"}).status_code == 409  # too few
    assert qa.post("/api/products/bracket/teach", json={"target": 60, "reason": "new part"}).status_code == 200
    assert read_control(control_path(tmp_path / "status.json"))["teach"]["product"] == "bracket"
    assert qa.post("/api/products/bracket/train", json={"reason": "first model"}).status_code == 409    # no images yet
    r = qa.post("/api/products/bracket/images", json={"images": ["not a picture"], "reason": "files"})
    assert r.status_code == 409 and "readable" in r.json()["detail"]
    r = qa.post("/api/products/bracket/images", json={"images": [_png(i) for i in range(31)], "reason": "from the lab"})
    assert r.status_code == 200 and r.json()["images"] == 31
    assert qa.post("/api/products/bracket/train", json={"reason": "first model"}).status_code == 200
    assert qa.post("/api/products/bracket/train", json={"reason": "again"}).status_code == 409        # already queued
    jobs = JobQueue(tmp_path / "jobs").jobs()
    assert len(jobs) == 1 and jobs[0]["params"]["candidates"] == ["patchcore_dinov2_s"] and jobs[0]["by"] == "asha"
    p = qa.get("/api/products").json()
    bracket = next(x for x in p["products"] if x["name"] == "bracket")
    assert bracket["views"][0]["images"] == 31 and bracket["views"][0]["job"]["status"] == "queued"
    assert not bracket["ready"] and bracket["teaching"]["target"] == 60
    assert operator.post("/api/products/bracket/run", json={"reason": "order 7"}).status_code == 403
    assert setter.post("/api/products/nothing/run", json={"reason": "order 7"}).status_code == 409
    r = setter.post("/api/products/bracket/run", json={"reason": "order 7"})
    assert r.status_code == 200 and r.json()["ready"] is False
    assert qa.get("/api/products").json()["running"] == "bracket"
    assert qa.post("/api/teaching/stop", json={"reason": "enough"}).status_code == 200
    assert qa.post(f"/api/jobs/{jobs[0]['id']}/cancel", json={"reason": "wrong parts"}).status_code == 200
    assert JobQueue(tmp_path / "jobs").get(jobs[0]["id"])["status"] == "cancelled"
    assert _audit(tmp_path) == ["teach_start", "teach_images", "train_request", "changeover", "teach_stop", "job_cancel"]


def test_changeover_is_refused_where_the_machine_names_the_product(site):
    cfg, tmp_path, client = site
    cfg["inspection"]["recipe_from_scalar"] = "mold_id"
    app = create_app(cfg)
    c = TestClient(app, headers=HEADERS)
    assert c.post("/api/login", json={"name": "ravi", "password": PASSWORD}).status_code == 200
    r = c.post("/api/products/default/run", json={"reason": "order 7"})
    assert r.status_code == 409 and "machine" in r.json()["detail"]


def test_oversized_requests_are_refused_before_they_are_read(site):
    _, _, client = site
    r = client("asha").post("/api/products/bracket/images", content=b"x", headers={"content-length": str(50 * 2**20)})
    assert r.status_code == 413


def _fake_python(tmp_path, body):
    script = tmp_path / "fake.py"
    script.write_text(body)
    return script


class FakeWorker(JobWorker):
    def __init__(self, *a, script, **k):
        super().__init__(*a, **k)
        self.script = script

    def _command(self, job, report, model):
        return [sys.executable, str(self.script), str(report), str(model)]


def test_a_finished_training_is_registered_as_a_shadow_and_a_failure_says_why(tmp_path):
    queue = JobQueue(tmp_path / "jobs")
    ok = _fake_python(tmp_path, """import json, sys
from pathlib import Path
print("Evaluating patchcore_dinov2_s", flush=True)
Path(sys.argv[2]).write_bytes(b"model")
Path(sys.argv[1]).write_text(json.dumps({"selected": {"x": "patchcore_dinov2_s"}, "results": [
    {"candidate": "patchcore_dinov2_s", "image_auroc": 0.99, "calibrated_recall": 0.9, "calibrated_frr": 0.0}]}))
""")
    worker = FakeWorker(queue, registry_dir=str(tmp_path / "reg"), work_dir=tmp_path / "cand", script=ok)
    job = queue.submit("train", {"product": "bracket", "model_recipe": "bracket", "images": 120,
                                 "images_dir": "x", "candidates": ["patchcore_dinov2_s"]}, by="asha")
    done = worker.run_once()
    assert done["id"] == job["id"] and done["status"] == "done", done
    manifest = VisionModelRegistry(tmp_path / "reg").manifest("bracket", "anomaly")
    assert manifest["shadow"] == done["result"]["version"] and manifest.get("active") is None     # judges nothing yet
    assert manifest["versions"][manifest["shadow"]]["metrics"]["calibrated_recall"] == 0.9
    assert worker.run_once() is None                                                              # nothing left

    bad = _fake_python(tmp_path, "import sys\nprint('loading')\nraise SystemExit('RuntimeError: CUDA out of memory')\n")
    worker.script = bad
    queue.submit("train", {"model_recipe": "housing", "images_dir": "x", "candidates": []}, by="asha")
    failed = worker.run_once()
    assert failed["status"] == "failed" and "out of memory" in failed["error"]


def test_a_job_left_running_by_a_restart_is_marked_failed(tmp_path):
    queue = JobQueue(tmp_path / "jobs")
    job = queue.submit("train", {"model_recipe": "a"}, by="asha")
    job["status"] = "running"
    queue.save(job)
    JobWorker(queue, registry_dir=None).recover()
    assert queue.get(job["id"])["status"] == "failed"


def test_approved_retraining_runs_without_anyone_typing_a_command(tmp_path):
    reg = VisionModelRegistry(tmp_path / "reg")
    request = reg.request_retrain("bracket", camera_id="top", reason="drift")
    queue = JobQueue(tmp_path / "jobs")
    worker = JobWorker(queue, registry_dir=str(tmp_path / "reg"))
    worker.queue_approved_retraining()
    assert queue.jobs() == []                                   # pending: a person must approve first
    reg.decide(request["id"], approve=True, by="asha")
    worker.queue_approved_retraining()
    worker.queue_approved_retraining()
    jobs = queue.jobs()
    assert len(jobs) == 1 and jobs[0]["kind"] == "retrain" and jobs[0]["by"] == "asha"


def test_dinomaly_is_only_tried_with_enough_good_images_to_calibrate_it():
    assert train_candidates(120) == ["patchcore_dinov2_s"]
    assert "dinomaly_dinov2reg_b" in train_candidates(600)
