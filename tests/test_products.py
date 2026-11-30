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


def test_unusual_images_are_flagged_by_a_robust_limit():
    from src.inference.anomaly.screen import unusual

    scores = [0.09, 0.1, 0.095, 0.11, 0.092, 0.1, 0.36, 0.098, 0.105, 0.101]
    flagged, limit = unusual(scores)
    assert flagged == [6] and 0.11 < limit < 0.36
    assert unusual([0.1] * 10)[0] == []


def test_taught_images_are_shown_and_a_part_that_was_not_good_is_moved_aside(site):
    cfg, tmp_path, client = site
    qa = client("asha")
    qa.post("/api/products/bracket/images", json={"images": [_png(i) for i in range(3)], "reason": "lab"})
    name = sorted((tmp_path / "teach" / "bracket").iterdir())[0].name
    assert qa.get(f"/teach/bracket/{name}").status_code == 200
    for bad in ("../users.json", "..%2Fusers.json", ".hidden.png"):
        assert qa.get(f"/teach/bracket/{bad}").status_code == 404
    assert client("om").post("/api/teach/bracket/remove", json={"files": [name], "reason": "scratched"}).status_code == 403
    r = qa.post("/api/teach/bracket/remove", json={"files": [name], "reason": "it was scratched"})
    assert r.status_code == 200 and r.json()["images"] == 2
    assert (tmp_path / "teach" / "_removed" / "bracket" / name).exists()           # moved aside, not deleted
    assert qa.post("/api/teach/bracket/remove", json={"files": ["nope.png"], "reason": "x y z"}).status_code == 404


def test_training_screens_the_images_first_and_reports_the_unusual_ones(tmp_path):
    queue = JobQueue(tmp_path / "jobs")
    script = tmp_path / "fake.py"
    script.write_text("""import json, sys
from pathlib import Path
args = sys.argv[1:]
if "--images" in args:
    Path(args[args.index("--out") + 1]).write_text(json.dumps({"unusual": [{"file": "odd.png", "score": 0.4}]}))
else:
    Path(args[args.index("--save-best") + 1]).write_bytes(b"m")
    Path(args[args.index("--out") + 1]).write_text(json.dumps({"selected": {"x": "p"}, "results": [{"candidate": "p"}]}))
""")
    worker = JobWorker(queue, registry_dir=str(tmp_path / "reg"), work_dir=tmp_path / "cand", python=sys.executable)
    worker._command = lambda job, report, model: [sys.executable, str(script), "--save-best", str(model), "--out", str(report)]
    original = worker._commands

    def commands(job, report, model):
        out = original(job, report, model)
        return [[sys.executable, str(script), *c[c.index("--images"):]] if "--images" in c else c for c in out]
    worker._commands = commands
    queue.submit("train", {"model_recipe": "bracket", "images_dir": "x", "images": 120, "candidates": ["p"],
                           "screen": True}, by="asha")
    job = worker.run_once()
    assert job["status"] == "done" and job["result"]["unusual"] == ["odd.png"]


def test_recalibration_follows_the_line_and_offers_a_shadow(tmp_path):
    import cv2 as _cv2

    from src.inference.anomaly.patchcore import PatchCoreDetector
    from src.inference.good_pool import GoodPartPool
    from src.inference.model_registry import main as registry
    from src.process.synthetic_parts import render_part

    det = PatchCoreDetector(backbone="resnet18", image_size=160)
    det.fit([render_part(160, 120, None, seed=s) for s in range(30)])
    det.save(tmp_path / "m.pt")
    reg = VisionModelRegistry(tmp_path / "reg")
    reg.register("housing", "anomaly", tmp_path / "m.pt", activate=True, by="asha")
    before = det.threshold
    pool = GoodPartPool(tmp_path / "pool", "housing", calibration_every_n=1)
    for s in range(12):                              # the line has moved: its good parts are brighter now
        frame = _cv2.convertScaleAbs(render_part(160, 120, None, seed=200 + s), alpha=1.0, beta=40)
        pool.sample(frame, verdict="pass", camera_id="cam", normalized_score=0.95 if s == 0 else 0.3, image_sha=f"s{s}")
    command = ["--root", str(tmp_path / "reg"), "recalibrate", "housing", "--by", "asha", "--pool-dir", str(tmp_path / "pool"),
               "--review-dir", str(tmp_path / "review"), "--views", "2", "--part-frr", "0.4", "--confidence", "0.5",
               "--work-dir", str(tmp_path / "work")]
    with pytest.raises(ValueError, match="need a person"):
        registry(command)
    (tmp_path / "review").mkdir()
    (tmp_path / "review" / "a.json").write_text(json.dumps({"image_sha": "s0", "review": {"verdict": "pass"}}))
    result = registry(command)
    manifest = reg.manifest("housing", "anomaly")
    assert manifest["shadow"] == result["version"] and manifest["active"] != result["version"]   # a person promotes it
    assert result["threshold"] != pytest.approx(before) and result["images"] == 12
    from src.inference.anomaly.registry import load_detector

    new = load_detector(reg.path_of("housing", "anomaly", result["version"]), device="cpu")
    assert new.calibration["n_views"] == 2 and new.calibration["calibrated_on"] == "leave_one_out"   # kept from training
    assert new.calibration["recalibrated_on"] == "12 line parts"
