"""Stage 6: reading the part's own code, and tracing a part by it."""
from __future__ import annotations

import csv
import io
import types

import cv2
import numpy as np
import pytest
import zxingcpp
from fastapi.testclient import TestClient

from src.camera.inspection import InspectionMixin
from src.camera.part_code import BAD_CODE, NO_CODE, REPEATED_CODE, PartCodeReader
from src.config.schema import validate
from src.console.server import create_app
from src.operations.reports import parts_csv
from src.process.models import InspectionRecord, ProcessCycle
from src.process.store import ProcessStore
from src.process.synthetic_parts import render_part


def _code(text: str, fmt: str = "DataMatrix", scale: int = 8, angle: float = 0, contrast: float = 1.0) -> np.ndarray:
    img = np.array(zxingcpp.create_barcode(text, getattr(zxingcpp.BarcodeFormat, fmt)).to_image(scale=scale))
    side = int(np.hypot(*img.shape)) + 40
    canvas = np.full((side, side), 255, np.uint8)
    y, x = (side - img.shape[0]) // 2, (side - img.shape[1]) // 2
    canvas[y:y + img.shape[0], x:x + img.shape[1]] = img
    canvas = cv2.warpAffine(canvas, cv2.getRotationMatrix2D((side / 2, side / 2), angle, 1), (side, side), borderValue=255)
    return np.clip(128 + (canvas.astype(np.float32) - 128) * contrast, 0, 255).astype(np.uint8)


def _part_with(code: np.ndarray, x: int = 760, y: int = 20) -> np.ndarray:
    frame = render_part(1280, 960, None, seed=3)
    frame[y:y + code.shape[0], x:x + code.shape[1]] = cv2.cvtColor(code, cv2.COLOR_GRAY2BGR)
    return frame


@pytest.mark.parametrize("fmt,angle,contrast", [("DataMatrix", 0, 1.0), ("DataMatrix", 45, 1.0), ("DataMatrix", 137, 1.0),
                                                ("DataMatrix", 0, 0.25), ("QRCode", 90, 1.0), ("Code128", 0, 1.0)])
def test_codes_are_read_at_any_angle_and_at_low_contrast(fmt, angle, contrast):
    frame = _part_with(_code("QX-2026-000123", fmt, scale=3 if fmt == "Code128" else 8, angle=angle, contrast=contrast),
                       x=600 if fmt == "Code128" else 760)
    got = PartCodeReader({}).read(frame)
    assert got is not None and got.text == "QX-2026-000123"


def test_an_unreadable_or_invalid_code_is_named_and_the_region_limits_the_search():
    reader = PartCodeReader({"pattern": r"QX-\d{4}-\d{6}", "roi": [0.55, 0.0, 1.0, 0.5]})
    assert reader.problem(reader.read(render_part(1280, 960, None, seed=3))) == NO_CODE
    assert reader.problem(reader.read(_part_with(_code("WRONG-1")))) == BAD_CODE
    assert reader.problem(reader.read(_part_with(_code("QX-2026-000123")))) is None
    assert reader.read(_part_with(_code("QX-2026-000123"), x=20, y=600)) is None        # outside the region
    with pytest.raises(ValueError):
        PartCodeReader({"roi": [0.5, 0.5, 0.2, 0.9]})
    with pytest.raises(ValueError):
        PartCodeReader({"formats": ["NotACode"]})


def test_the_same_code_on_two_parts_is_found(tmp_path):
    store = ProcessStore(tmp_path / "p.db")
    store.save_inspection(InspectionRecord("a", "top", 100.0, "pass", cycle_id="c1", part_code="QX-1"))
    assert store.part_code_seen("QX-1", cycle_id="c1", ts=101.0) is None         # another view of the same part
    assert store.part_code_seen("QX-1", cycle_id="c2", ts=200.0)["cycle_id"] == "c1"
    assert store.part_code_seen("QX-2", cycle_id="c2", ts=200.0) is None


class _Station(InspectionMixin):
    def __init__(self, store, reject):
        self.part_code_reader = PartCodeReader({"reject": reject, "pattern": r"QX-\d+"})
        self._code_cameras = {"top"}
        self.process_service = types.SimpleNamespace(store=store)


def test_the_station_reads_codes_only_on_its_code_camera_and_flags_repeats(tmp_path):
    store = ProcessStore(tmp_path / "p.db")
    station = _Station(store, reject=True)
    frame = _part_with(_code("QX-77"))
    assert station._read_code("side", frame, "c1", 10.0, None) == (None, None)        # not a code camera
    assert station._read_code("top", frame, "c1", 10.0, "too dark") == (None, None)   # imaging fault: judged as such
    code, problem = station._read_code("top", frame, "c1", 10.0, None)
    assert code.text == "QX-77" and problem is None
    store.save_inspection(InspectionRecord("a", "top", 10.0, "pass", cycle_id="c1", part_code="QX-77"))
    assert station._read_code("top", frame, "c2", 20.0, None)[1] == REPEATED_CODE
    assert station._read_code("top", render_part(1280, 960, None, seed=3), "c3", 30.0, None)[1] == NO_CODE


def test_a_part_is_found_by_its_code_and_the_code_is_in_the_exports(tmp_path):
    cfg = {"process": {"db_path": str(tmp_path / "p.db"), "machine_id": "imm_1"}, "cameras": [{"id": "top", "read_code": True}],
           "console": {"status_path": str(tmp_path / "s.json")}, "inspection": {"part_code": {"formats": ["DataMatrix"]}}}
    validate(cfg)                                             # the new keys are known to the strict config
    store = ProcessStore(tmp_path / "p.db")
    for i, code in enumerate(["QX-1", "QX-2", "QX-2"]):
        store.save_cycle(ProcessCycle(f"c{i}", "imm_1", i, 1000.0 + i * 10, 1005.0 + i * 10), {"a": 1.0})
        store.save_inspection(InspectionRecord(f"v{i}", "top", 1006.0 + i * 10, "pass", cycle_id=f"c{i}", part_code=code))
    c = TestClient(create_app(cfg))
    assert c.get("/api/find?code=QX-1").json()["parts"][0]["key"] == "c0#0"
    twice = c.get("/api/find?code=QX-2").json()
    assert twice["repeated"] and {p["key"] for p in twice["parts"]} == {"c1#0", "c2#0"}
    assert c.get("/api/find?code=nothing").json()["parts"] == []
    assert c.get("/api/part/c0?cavity=0").json()["part_code"] == "QX-1"
    from src.console.data import ConsoleData
    rows = list(csv.DictReader(io.StringIO(parts_csv(ConsoleData(cfg), 990.0, 1100.0))))
    assert [r["part_code"] for r in rows] == ["QX-1", "QX-2", "QX-2"]


@pytest.mark.parametrize("reject", [True, False])
def test_a_required_code_decides_the_verdict_and_is_always_in_the_audit_trail(tmp_path, reject):
    import json

    from src.camera.part_inspection import CompletedPart
    from test_model_ops import _reject_path_manager, _StubStack

    cm, state = _reject_path_manager(tmp_path, _StubStack(False, "v", 0.2))      # the model passes the part
    cm.part_code_reader, cm._code_cameras = PartCodeReader({"reject": reject}), {"cam"}
    cm._inspect_part(state, CompletedPart("cam", 1.0, 2.0, render_part(640, 480, None, seed=3), 7, 3))
    cm._inspect_part(state, CompletedPart("cam", 3.0, 4.0, _part_with(_code("QX-9"), x=400), 8, 3))
    views = [json.loads(x) for f in sorted((tmp_path / "audit").glob("*.jsonl")) for x in f.read_text().splitlines()
             if json.loads(x).get("camera_id") == "cam"]
    assert views[0]["part_code_problem"] == NO_CODE
    assert views[0]["verdict"] == ("fail" if reject else "pass")
    assert views[0]["defect_type"] == (NO_CODE if reject else None)
    assert views[1]["verdict"] == "pass" and views[1]["part_code"] == "QX-9" and views[1]["part_code_problem"] is None
