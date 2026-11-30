"""The whole station, running: capture threads, part detection, inspection, PLC, audit, stop.

Unit tests cover each piece; this runs them together for a few seconds on simulated cameras,
as on a line, so a fault in how they meet shows up here.
"""
from __future__ import annotations

import json
import time

import pytest

from src.camera.camera_manager import CameraManager
from src.inference.audit_log import verify_chain
from src.operations.line_control import LineFollower, control_path, write_control

VIEW = {"enabled": True, "required_view": True, "source": "synthetic://view", "mock_inference": True,
        "synthetic_scene": "process", "part_dwell_s": 0.8, "fps": 15, "width": 320, "height": 240, "n_views": 2,
        "process_link": {"machine_id": "imm_1", "mode": "time", "transport_delay_s": 1.0}}
PROCESS = {"enabled": True, "source": "simulated", "db_path": "p.db", "machine_id": "imm_1", "models_dir": "pm",
           "simulator": {"seed": 11, "time_scale": 12.0}}


def _models(tmp_path):
    from src.inference.anomaly.patchcore import PatchCoreDetector
    from src.process.synthetic_parts import render_part

    paths = {}
    for face in (0, 1):
        det = PatchCoreDetector(backbone="resnet18", image_size=160)
        det.fit([render_part(320, 240, None, seed=s, face=face) for s in range(30)])
        det.save(tmp_path / f"face{face}.pt")
        paths[f"default-v{face}"] = {"anomaly_model": str(tmp_path / f"face{face}.pt")}
    return paths


def _run(cm, cfg, seconds):
    """As main.py runs it: the simulated machine makes parts, the cameras see each face."""
    from src.process.service import ProcessIntelligenceService
    from src.process.sources import build_cycle_sources

    service = ProcessIntelligenceService(cfg["process"], cameras_cfg=cfg["cameras"])
    for source in build_cycle_sources(cfg["process"]):
        service.attach_source(source)
    cm.attach_process_service(service)
    service.start()
    cm.start()
    try:
        time.sleep(seconds)
        return {s.camera_id: s for s in cm.workers.values()}
    finally:
        cm.stop_all_streams()
        service.stop()


def test_a_running_station_judges_parts_records_them_and_stops_cleanly(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    cfg = {"cameras": [{**VIEW, "id": "a", "view_index": 0, "model_view": "v0"},
                       {**VIEW, "id": "b", "view_index": 1, "model_view": "v1"}],
           "inspection": {"enabled": True, "audit": {"dir": "audit"}, "recipes": _models(tmp_path)},
           "telemetry": {"mode": "simulated"}, "process": PROCESS}
    cm = CameraManager(config_data=cfg)
    states = _run(cm, cfg, 14)
    for camera in ("a", "b"):
        s = states[camera]
        assert s.frames_captured > 60, s.frames_captured                  # both capture threads ran
        assert s.parts_inspected >= 3                                     # parts found and judged by the real model
        assert s.parts_not_inspected <= 1                                 # at most the part the stop cut off
    status = json.loads(cm.status_path.read_text())
    assert set(status["workers"]) == {"a", "b"}
    chain = verify_chain("audit")
    assert chain["ok"] and chain["records"] >= 6                          # every view and part verdict, intact
    assert all(not t.is_alive() for t in (cm._monitor_thread, cm._reflex_thread, cm._disk_writer_thread))


def test_a_product_without_a_model_is_never_passed_and_its_parts_are_taught(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    cfg = {"cameras": [{**VIEW, "id": "a", "view_index": 0, "n_views": 1}],
           "inspection": {"enabled": True, "audit": {"dir": "audit"}}, "telemetry": {"mode": "simulated"}, "process": PROCESS}
    cm = CameraManager(config_data=cfg)
    path = control_path(cm.status_path)
    write_control(path, {"product": "bracket", "teach": {"product": "bracket", "target": 3}})
    follower = LineFollower(path, cm, teach_dir=tmp_path / "teach")
    cm.line_follower = follower
    follower.poll()
    states = _run(cm, cfg, 12)
    assert states["a"].parts_inspected == 0 and states["a"].parts_not_inspected >= 2     # no model: never a pass
    assert cm.camera_recipes["a"] == "bracket"
    taught = list((tmp_path / "teach" / "bracket").glob("*.png"))
    assert 1 <= len(taught) <= 3                                          # kept from cleanly seen parts, up to the target
    records = [json.loads(x) for f in (tmp_path / "audit").glob("*.jsonl") for x in f.read_text().splitlines()]
    assert records and all(r.get("verdict") != "pass" for r in records)


@pytest.fixture(autouse=True)
def _quiet_singletons():
    """The station registers process-wide services; leave none behind for other tests."""
    yield
    from src.core.factory_manager import FactoryManager
    reset = getattr(FactoryManager, "reset", None)
    if callable(reset):
        reset()
