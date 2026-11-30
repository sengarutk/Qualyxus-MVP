"""Stage 5: what the line learns from people, and the benchmark's honest choice of model."""
from __future__ import annotations

import json

import cv2
import numpy as np

from src.inference.anomaly.monitoring import ReviewQueue, defect_crop, ingest_reviews
from src.inference.learning import ReviewLearner
from src.inference.model_registry import VisionModelRegistry
from src.process.synthetic_parts import render_part


def _review(tmp_path, n, defect, verdict, recipe="housing", model_verdict="fail"):
    queue = ReviewQueue(tmp_path / "review")
    out = []
    for i in range(n):
        image = render_part(320, 240, defect, seed=1000 * hash(defect or "") % 997 + i)
        path = queue.add("top", image, normalized_score=1.2, verdict=model_verdict, bbox=(150, 80, 230, 160),
                         recipe=recipe)
        meta = json.loads(path.read_text())
        meta["review"] = {"verdict": verdict, "defect_type": defect if verdict == "fail" else None, "reviewer": "asha"}
        path.write_text(json.dumps(meta))
        out.append(path)
    return out


def test_reviews_become_audits_and_named_crops_per_product(tmp_path):
    _review(tmp_path, 2, "flash", "fail")
    _review(tmp_path, 1, None, "pass", recipe="cover")
    audits = []
    service = type("S", (), {"record_audit": staticmethod(lambda c, v, **k: audits.append(v))})
    for path in (tmp_path / "review" / "top").glob("*.json"):
        meta = json.loads(path.read_text())
        meta["cycle_id"] = "m-1"
        path.write_text(json.dumps(meta))
    stats = ingest_reviews(tmp_path / "review", process_service=service, crops_dir=tmp_path / "crops")
    assert stats == {"audits": 3, "typing_crops": 2, "model_correct": 2, "model_wrong": 1, "false_rejects": 1}
    crops = list((tmp_path / "crops" / "housing" / "flash").glob("*.png"))
    assert len(crops) == 2 and cv2.imread(str(crops[0])).shape[:2] != (240, 320)     # cut around the defect
    assert ingest_reviews(tmp_path / "review", crops_dir=tmp_path / "crops") == {}        # each item once


def test_crop_stays_inside_the_image():
    image = np.zeros((100, 100, 3), np.uint8)
    assert defect_crop(image, (90, 90, 120, 130)).shape[:2] == (28, 25)
    assert defect_crop(image, None) is image


def test_an_escape_found_by_a_person_raises_an_alarm(tmp_path):
    from src.console.data import ConsoleData

    _review(tmp_path, 1, "short_shot", "fail", model_verdict="pass")
    learner = ReviewLearner({"review": {"dir": str(tmp_path / "review"), "crops_dir": str(tmp_path / "crops")}},
                            status_path=tmp_path / "live" / "learning.json")
    assert learner.run_once()["escapes"] == 1
    assert learner.run_once()["escapes"] == 1                       # counted once
    data = ConsoleData({"console": {"status_path": str(tmp_path / "live" / "camera_status.json")}})
    titles = [a["title"] for a in data.state()["alarms"]]
    assert "Defects the model passed" in titles


def test_named_defects_train_a_naming_model_that_waits_for_a_person(tmp_path):
    for defect in ("flash", "short_shot"):
        _review(tmp_path, 6, defect, "fail")
    registry = tmp_path / "reg"
    learner = ReviewLearner({"review": {"dir": str(tmp_path / "review"), "crops_dir": str(tmp_path / "crops")},
                             "registry_dir": str(registry)}, status_path=tmp_path / "learning.json")
    state = learner.run_once()
    manifest = VisionModelRegistry(registry).manifest("housing", "typing")
    assert state["trained"] == {"housing": 12}
    assert manifest["active"] is None and manifest["shadow"] == "v0001"       # a person promotes it
    assert manifest["history"][0]["by"] == "system:learning"
    assert learner.run_once()["trained"] == {"housing": 12}                    # nothing new, no new model
    assert len(manifest["versions"]) == len(VisionModelRegistry(registry).manifest("housing", "typing")["versions"])


def test_one_type_is_not_enough_to_learn_names(tmp_path):
    _review(tmp_path, 8, "flash", "fail")
    learner = ReviewLearner({"review": {"dir": str(tmp_path / "review"), "crops_dir": str(tmp_path / "crops")},
                             "registry_dir": str(tmp_path / "reg")}, status_path=tmp_path / "learning.json")
    assert learner.run_once()["trained"] == {}


def test_console_asks_for_the_defect_name_and_offers_known_ones(tmp_path):
    from fastapi.testclient import TestClient

    from src.console.server import create_app
    from src.operations.auth import UserStore

    (tmp_path / "crops" / "housing" / "flash").mkdir(parents=True)
    path = ReviewQueue(tmp_path / "review").add("top", np.zeros((40, 60, 3), np.uint8), normalized_score=1.0,
                                                verdict="fail")
    UserStore(tmp_path / "u.json").add("asha", "long enough password", "QA")
    cfg = {"console": {"users_file": str(tmp_path / "u.json")}, "cameras": [],
           "inspection": {"review": {"dir": str(tmp_path / "review"), "crops_dir": str(tmp_path / "crops")},
                          "audit": {"dir": str(tmp_path / "audit"), "key_file": str(tmp_path / "k")}}}
    client = TestClient(create_app(cfg), headers={"X-Qualyxus": "1"})
    client.post("/api/login", json={"name": "asha", "password": "long enough password"})
    assert client.get("/api/work").json()["defect_types"] == ["flash"]
    url = f"/api/review/top/{path.stem}"
    assert client.post(url, json={"verdict": "fail"}).status_code == 409
    assert client.post(url, json={"verdict": "fail", "defect_type": "Flash "}).status_code == 200
    assert json.loads(path.read_text())["review"]["defect_type"] == "Flash"


def test_model_is_chosen_on_validation_never_on_the_test_set():
    from src.inference.anomaly.benchmark import select_best

    test_winner = {"candidate": "a", "frr_at_recall_100": 0.1, "calibrated_recall": 0.9, "val_calibrated_recall": 0.5,
                   "latency_ms_mean": 10}
    val_winner = {"candidate": "b", "frr_at_recall_100": 0.5, "calibrated_recall": 0.6, "val_calibrated_recall": 0.8,
                  "latency_ms_mean": 10}
    assert select_best([test_winner, val_winner], on_validation=True)["candidate"] == "b"
    assert select_best([test_winner, val_winner])["candidate"] == "a"


def test_validation_split_takes_only_training_goods():
    from src.inference.anomaly.datasets import AnomalyDataset, split_validation

    goods = [render_part(160, 120, None, s) for s in range(50)]
    test = [render_part(160, 120, "flash", 900 + s) for s in range(4)]
    trimmed, validation = split_validation(AnomalyDataset("x", goods, test, [1] * 4))
    assert len(trimmed.train_good) == 40 and trimmed.test_images is test
    assert validation.test_labels.count(0) == 10 and validation.test_labels.count(1) == 10
    assert not any(any(v is t for t in test) for v in validation.test_images)
