"""Stage 6: rule checks (presence, count, position, measure, match) beside the AI."""
from __future__ import annotations

import csv
import io
import json
import types

import cv2
import numpy as np
import pytest

from src.config.schema import ConfigError, validate
from src.inference.checks import RuleChecks, main
from src.operations.reports import checks_summary, measurements_csv
from src.process.store import ProcessStore


def _part(holes=4, clip=True, tab=100, label="LOT 42", dx=0, dy=0, angle=0.0) -> np.ndarray:
    """A light plate on a dark belt, with features of known size; centre (400, 300)."""
    f = np.full((600, 800, 3), 40, np.uint8)
    cv2.rectangle(f, (200, 150), (600, 450), (200, 200, 200), -1)
    for i in range(holes):
        cv2.circle(f, (300 + i * 60, 300), 12, (30, 30, 30), -1)
    if clip:
        cv2.rectangle(f, (220, 170), (250, 200), (20, 20, 20), -1)
    cv2.rectangle(f, (350, 180), (350 + tab - 1, 220), (60, 60, 60), -1)      # exactly `tab` pixels wide
    cv2.putText(f, label, (420, 420), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (10, 10, 10), 2)
    m = cv2.getRotationMatrix2D((400, 300), angle, 1)
    m[:, 2] += (dx, dy)
    return cv2.warpAffine(f, m, (800, 600), borderValue=(40, 40, 40))


@pytest.fixture
def checks(tmp_path):
    cv2.imwrite(str(tmp_path / "label.png"), cv2.cvtColor(_part(), cv2.COLOR_BGR2GRAY)[395:430, 415:520])
    cfg = {"mm_per_px": 0.05, "reference_pose": [400, 300, 0], "rules": [
        {"name": "clip", "type": "presence", "roi": [0.27, 0.28, 0.32, 0.34], "min_fraction": 0.3},
        {"name": "holes", "type": "count", "roi": [0.33, 0.45, 0.72, 0.55], "min": 4, "max": 4, "min_area": 0.5},
        {"name": "seated", "type": "position", "tolerance": 1.0, "angle_tolerance": 2},
        {"name": "tab", "type": "measure", "roi": [0.42, 0.31, 0.60, 0.35], "min": 4.9, "max": 5.1},
        {"name": "label", "type": "match", "roi": [0.50, 0.64, 0.68, 0.74], "template": "label.png"}]}
    return RuleChecks(cfg, base_dir=tmp_path), cfg


def _failed(checks, frame):
    return {r.name for r in checks.run(frame) if not r.ok}


def test_each_check_finds_its_fault_and_nothing_else(checks):
    rc, _ = checks
    assert _failed(rc, _part()) == set()
    assert _failed(rc, _part(holes=3)) == {"holes"}
    assert _failed(rc, _part(clip=False)) == {"clip"}
    assert _failed(rc, _part(tab=110)) == {"tab"}
    assert _failed(rc, _part(label="")) == {"label"}
    assert _failed(rc, _part(dx=40)) == {"seated"}                       # 2 mm off
    assert _failed(rc, _part(angle=8)) == {"seated"}                     # turned beyond 2 degrees


def test_areas_follow_the_part_and_lengths_are_in_millimetres(checks):
    rc, _ = checks
    assert _failed(rc, _part(dx=10, dy=-6, angle=1.0)) == set()         # within tolerance: every area still on its feature
    tab = next(r for r in rc.run(_part()) if r.name == "tab")
    assert tab.unit == "mm" and abs(tab.value - 5.0) <= 0.05             # 100 px at 0.05 mm, to one pixel
    assert abs(next(r for r in rc.run(_part(tab=104)) if r.name == "tab").value - 5.2) <= 0.05


def test_a_frame_without_the_part_fails_every_check(checks):
    rc, _ = checks
    results = rc.run(np.full((600, 800, 3), 40, np.uint8))
    assert results and all(not r.ok and r.detail == "part not found" for r in results)


@pytest.mark.parametrize("rule,message", [
    ({"name": "a", "type": "volume", "roi": [0, 0, 1, 1]}, "type must be"),
    ({"name": "a", "type": "count", "roi": [0.5, 0, 0.2, 1]}, "roi"),
    ({"name": "a", "type": "presence", "roi": [0, 0, 1, 1], "polarity": "grey"}, "polarity"),
    ({"name": "a", "type": "measure", "roi": [0, 0, 1, 1], "direction": "diagonal"}, "direction"),
    ({"name": "a", "type": "match", "roi": [0, 0, 1, 1], "template": "missing.png"}, "template"),
    ({"type": "count", "roi": [0, 0, 1, 1]}, "name")])
def test_setup_mistakes_are_refused_when_the_station_starts(rule, message):
    with pytest.raises(ValueError, match=message):
        RuleChecks({"rules": [rule]})
    with pytest.raises(ValueError, match="reference_pose"):
        RuleChecks({"rules": [{"name": "p", "type": "position"}]})


def test_the_config_knows_the_check_keys():
    good = {"inspection": {"checks": {"bracket-top": {"mm_per_px": 0.05, "rules": [{"name": "h", "type": "count",
                                                                                    "roi": [0, 0, 1, 1], "min": 4}]}}}}
    validate(good)
    good["inspection"]["checks"]["bracket-top"]["rules"][0]["minimum"] = 4
    with pytest.raises(ConfigError, match="minimum"):
        validate(good)


def test_a_failed_check_rejects_the_part_by_name_and_is_in_the_audit_trail(tmp_path, checks):
    from test_model_ops import _reject_path_manager, _StubStack

    from src.camera.part_inspection import CompletedPart

    rc, _ = checks
    cm, state = _reject_path_manager(tmp_path, _StubStack(False, "v", 0.2))     # the AI passes the part
    cm.rule_checks = {"housing": rc}
    cm._inspect_part(state, CompletedPart("cam", 1.0, 2.0, _part(), 7, 3))
    cm._inspect_part(state, CompletedPart("cam", 3.0, 4.0, _part(holes=3), 8, 3))
    views = [json.loads(x) for f in sorted((tmp_path / "audit").glob("*.jsonl")) for x in f.read_text().splitlines()
             if json.loads(x).get("camera_id") == "cam"]
    assert views[0]["verdict"] == "pass" and len(views[0]["checks"]) == 5
    assert views[1]["verdict"] == "fail" and views[1]["defect_type"] == "holes"
    assert next(c for c in views[1]["checks"] if c["name"] == "holes")["value"] == 3.0


def test_a_check_that_breaks_never_passes_the_part():
    from src.camera.inspection import InspectionMixin

    class Broken:
        def run(self, frame):
            raise RuntimeError("boom")

    station = InspectionMixin.__new__(InspectionMixin)
    station.rule_checks = {"r": Broken()}
    results = station._run_checks("r", np.zeros((10, 10, 3), np.uint8), None)
    assert len(results) == 1 and not results[0].ok
    assert station._run_checks("r", np.zeros((10, 10, 3), np.uint8), "too dark") == []   # judged as an imaging fault


def test_measurements_are_kept_summarised_with_cpk_and_exported(tmp_path, checks):
    from src.camera.inspection import InspectionMixin

    rc, _ = checks
    store = ProcessStore(tmp_path / "p.db")
    service = types.SimpleNamespace(store=store)
    rng = np.random.default_rng(1)
    for i in range(40):
        frame = _part(tab=100 + int(rng.integers(-1, 2)), holes=3 if i == 5 else 4)
        InspectionMixin._record_checks(service, "top", 100.0 + i, types.SimpleNamespace(cycle_id=f"c{i}", cavity=0),
                                       "bracket-top", rc.run(frame))
    data = types.SimpleNamespace(store=store)
    summary = {c["name"]: c for c in checks_summary(data, 0, 1000)}
    assert summary["holes"]["n"] == 40 and summary["holes"]["failed"] == 1
    tab = summary["tab"]
    assert tab["unit"] == "mm" and 4.9 < tab["mean"] < 5.1 and tab["low"] == 4.9 and tab["high"] == 5.1 and "cpk" in tab
    rows = list(csv.DictReader(io.StringIO(measurements_csv(data, 0, 1000))))
    assert len(rows) == 200 and {r["check"] for r in rows} == {"clip", "holes", "seated", "tab", "label"}


def test_checks_can_be_tried_and_templates_cut_from_the_command_line(tmp_path, capsys, checks):
    _, cfg = checks
    image = tmp_path / "part.png"
    cv2.imwrite(str(image), _part())
    assert main(["--recipe", "x", "--image", str(image), "--cut-template", "0.52", "0.66", "0.65", "0.72",
                 str(tmp_path / "cut.png")]) == 0
    assert cv2.imread(str(tmp_path / "cut.png")) is not None
