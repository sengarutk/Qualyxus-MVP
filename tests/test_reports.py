"""Stage 6: shift reports, exports for SPC and quality systems, results to the MES."""
from __future__ import annotations

import csv
import datetime as dt
import hashlib
import hmac
import io
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import numpy as np
import pytest
from fastapi.testclient import TestClient

from src.console.data import ConsoleData
from src.console.server import create_app
from src.inference.audit_log import record_person
from src.operations.mes import MesPusher, part_key
from src.operations.reports import ShiftArchiver, cycles_csv, parts_csv, shift_report, shift_report_html, shift_window
from src.process.models import InspectionRecord, ProcessCycle
from src.process.store import ProcessStore

T0 = dt.datetime(2026, 11, 30, 6, 0).timestamp()     # a morning shift starts


def _at(hour: int, minute: int = 0, day: int = 30) -> float:
    return (dt.datetime(2026, 11, 30, hour, minute) + dt.timedelta(days=day - 30)).timestamp()


def test_shift_windows_follow_the_plant_clock():
    cfg = {}
    assert shift_window(cfg, now=_at(10)) == ("Morning", _at(6), _at(14))
    assert shift_window(cfg, now=_at(10), back=1) == ("Night", _at(22, day=29), _at(6))
    assert shift_window(cfg, now=_at(3)) == ("Night", _at(22, day=29), _at(6))
    two = {"reports": {"shifts": [{"name": "Day", "start": "08:00"}, {"name": "Late", "start": "20:00"}]}}
    assert shift_window(two, now=_at(21)) == ("Late", _at(20), _at(8, day=31))


@pytest.fixture
def line(tmp_path):
    cfg = {"process": {"db_path": str(tmp_path / "p.db"), "machine_id": "imm_1", "line_id": "Line 2", "source": "modbus"},
           "inspection": {"audit": {"dir": str(tmp_path / "audit"), "key_file": str(tmp_path / "k")}, "view_timeout_s": 1},
           "console": {"status_path": str(tmp_path / "status.json")}, "cameras": [{"id": "top"}],
           "reports": {"dir": str(tmp_path / "shifts")}}
    store = ProcessStore(tmp_path / "p.db")
    rng = np.random.default_rng(0)
    for i in range(140):                        # 100 baseline cycles, then 40 in the morning shift
        ts = T0 - 100 * 60 + i * 60 if i < 100 else T0 + (i - 100) * 300 + 30
        features = {"hold_pressure.active_median": float(rng.normal(600, 2)), "cushion_mm": float(rng.normal(5, .05))}
        if i == 130:
            features["hold_pressure.active_median"] = 640.0              # far outside the healthy band
        store.save_cycle(ProcessCycle(f"c{i}", "imm_1", i, ts - 20, ts), features)
        if i >= 100:
            verdict = "fail" if i in (110, 120, 130) else ("not_inspected" if i == 125 else "pass")
            store.save_inspection(InspectionRecord(f"v{i}", "top", ts + 5, verdict, cycle_id=f"c{i}",
                                                   defect_type="flash" if i in (110, 130) else None))
    record_person(str(tmp_path / "audit"), str(tmp_path / "k"), by="ravi", role="maintenance", what="changeover",
                  target="bracket", reason="order 7", ts=T0 + 3600)
    return cfg, tmp_path


def test_a_shift_report_says_what_was_made_why_parts_were_rejected_and_who_changed_what(line):
    cfg, _ = line
    report = shift_report(ConsoleData(cfg), T0, T0 + 8 * 3600, name="Morning")
    p = report["parts"]
    assert (p["total"], p["pass"], p["fail"], p["not_inspected"]) == (40, 36, 3, 1)
    assert p["first_pass_yield"] == round(36 / 39, 5)          # not-inspected parts are never counted as good
    assert report["rejects_by_defect"] == [{"defect": "flash", "parts": 2}, {"defect": "unnamed", "parts": 1}]
    assert sum(h["parts"] for h in report["hours"]) == 40
    hold = next(s for s in report["process"][0]["signals"] if s["signal"] == "Hold pressure")
    assert hold["n"] == 40 and hold["beyond_3_sigma"] >= 1
    assert [r["what"] for r in report["people"]] == ["Changeover"] and report["people"][0]["by"] == "ravi"
    page = shift_report_html(report)
    assert "Shift report: Morning" in page and "92.3%" in page and "order 7" in page and "<script" not in page


def test_exports_are_csv_that_spc_tools_read(line):
    cfg, _ = line
    data = ConsoleData(cfg)
    parts = list(csv.DictReader(io.StringIO(parts_csv(data, T0, T0 + 8 * 3600))))
    assert len(parts) == 40 and parts[10]["verdict"] == "fail" and parts[10]["defects"] == "flash"
    assert parts[0]["time"].endswith(dt.datetime.fromtimestamp(T0).astimezone().strftime("%z")[:3] + ":" +
                                     dt.datetime.fromtimestamp(T0).astimezone().strftime("%z")[3:])
    cycles = list(csv.DictReader(io.StringIO(cycles_csv(data, T0, T0 + 8 * 3600))))
    assert len(cycles) == 40 and cycles[30]["Hold pressure (bar)"] == "640.0" and cycles[30]["part_verdict"] == "fail"


def test_the_console_serves_reports_to_people_and_to_the_mes_by_token(line, monkeypatch):
    cfg, _ = line
    monkeypatch.setenv("QUALYXUS_API_TOKEN", "mes-read-token-123")
    c = TestClient(create_app(cfg))
    assert c.get("/export/parts.csv?back=0").status_code == 401
    auth = {"Authorization": "Bearer mes-read-token-123"}
    r = c.get(f"/export/parts.csv?start={T0}&end={T0 + 8 * 3600}", headers=auth)
    assert r.status_code == 200 and "attachment" in r.headers["content-disposition"] and r.text.count("\n") == 41
    assert c.get(f"/report/shift.html?start={T0}&end={T0 + 8 * 3600}", headers=auth).status_code == 200
    assert c.get(f"/api/report/shift?start={T0}&end={T0 + 40 * 86400}", headers=auth).status_code == 400
    assert c.get("/export/secrets.csv?back=0", headers=auth).status_code == 404
    assert len(c.get("/api/shifts", headers=auth).json()) == 9


def test_finished_shifts_are_kept_once(line):
    cfg, tmp_path = line
    archiver = ShiftArchiver(cfg)
    assert archiver.run_once(now=_at(14, 1)) is None                     # the shift's last parts are settling
    saved = archiver.run_once(now=_at(14, 5))
    assert saved and saved.exists() and saved.with_suffix(".json").exists()
    assert json.loads(saved.with_suffix(".json").read_text())["parts"]["total"] == 40
    assert archiver.run_once(now=_at(14, 10)) is None


class _Receiver(BaseHTTPRequestHandler):
    got: list = []
    answer = 200

    def do_POST(self):
        body = self.rfile.read(int(self.headers["content-length"]))
        type(self).got.append((dict(self.headers), body))
        self.send_response(type(self).answer)
        self.end_headers()

    def log_message(self, *a):
        pass


def test_every_part_reaches_the_mes_once_signed_and_none_are_lost_while_it_is_down(line, monkeypatch):
    cfg, tmp_path = line
    server = HTTPServer(("127.0.0.1", 0), _Receiver)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setenv("QUALYXUS_MES_TOKEN", "t0ken")
    monkeypatch.setenv("QUALYXUS_MES_SECRET", "s3cret")
    cfg["mes"] = {"url": f"http://127.0.0.1:{server.server_port}/parts", "allow_http": True, "batch": 25}
    pusher = MesPusher(cfg, state_path=tmp_path / "mes.json")
    pusher._save({"cursor_ts": T0 - 1})
    now = T0 + 8 * 3600
    _Receiver.answer = 503
    assert pusher.run_once(now=now)["backlog"] == 40 and _Receiver.got           # down: nothing advanced
    assert json.loads((tmp_path / "mes.json").read_text())["cursor_ts"] == T0 - 1
    _Receiver.got.clear()
    _Receiver.answer = 200
    first, second, third = pusher.run_once(now=now), pusher.run_once(now=now), pusher.run_once(now=now)
    assert (first["sent"], second["sent"], third["sent"]) == (25, 15, 0)
    keys = [p["key"] for _, body in _Receiver.got for p in json.loads(body)["parts"]]
    assert len(keys) == 40 == len(set(keys))                                     # each part once, in order
    headers, body = _Receiver.got[0]
    assert headers["Authorization"] == "Bearer t0ken"
    assert headers["X-Qualyxus-Signature"] == "sha256=" + hmac.new(b"s3cret", body, hashlib.sha256).hexdigest()
    assert json.loads(body)["schema"] == "qualyxus.parts.v1" and json.loads(body)["station"] == "Line 2"
    server.shutdown()


def test_the_mes_link_must_be_encrypted_unless_the_plant_says_otherwise(line):
    cfg, tmp_path = line
    cfg["mes"] = {"url": "http://mes.plant/parts"}
    with pytest.raises(ValueError, match="https"):
        MesPusher(cfg, state_path=tmp_path / "m.json")


def test_part_keys_are_stable():
    assert part_key({"cycle_id": "c1", "cavity": None, "ts": 1.0}) == "c1#0"
    assert part_key({"cycle_id": None, "cavity": None, "ts": 12.3456}) == "unlinked@12.346"
