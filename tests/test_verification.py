"""Stage 6: check-part runs and the attribute gauge study."""
from __future__ import annotations

import json
import time

import pytest
from fastapi.testclient import TestClient

from src.console.server import create_app
from src.operations.auth import UserStore
from src.operations.verification import check_outcome, match, study_stats
from src.process.models import InspectionRecord, ProcessCycle
from src.process.store import ProcessStore

PASSWORD = "long enough password"
HEADERS = {"X-Qualyxus": "1"}


def _p(ts, verdict, code=None, cycle=None):
    return {"ts": ts, "verdict": verdict, "part_code": code, "cycle_id": cycle or f"c{ts}", "cavity": 0}


def test_parts_answer_samples_by_code_or_in_order_and_only_after_the_start():
    run = {"started": 100.0, "items": [{"name": "good", "expect": "pass", "trial": 1},
                                       {"name": "short shot", "expect": "fail", "trial": 1, "code": "M-2"},
                                       {"name": "flash", "expect": "fail", "trial": 1}]}
    parts = [_p(90, "fail"), _p(101, "fail", "M-2"), _p(102, "pass"), _p(103, "not_inspected")]
    got = {r["name"]: r["got"] for r in match(run, parts)}
    assert got == {"good": "pass", "short shot": "fail", "flash": "not_inspected"}     # before the start: ignored
    outcome = check_outcome(match(run, parts))
    assert outcome["complete"] and not outcome["passed"] and outcome["wrong"] == ["flash"]
    assert outcome["missed_defects"] == []                                            # not inspected is no pass
    missed = check_outcome(match(run, [_p(101, "pass", "M-2"), _p(102, "pass"), _p(103, "fail")]))
    assert missed["missed_defects"] == ["short shot"]
    assert not check_outcome(match(run, [_p(102, "pass")]))["complete"]


def test_gauge_study_statistics_match_a_hand_calculation():
    results = [{"name": f"g{i}", "expect": "pass", "trial": t, "got": "pass", "right": True}
               for i in range(10) for t in (1, 2, 3)]
    for i in range(10):
        for t in (1, 2, 3):
            got = "pass" if (i == 0 and t == 2) else "fail"
            results.append({"name": f"b{i}", "expect": "fail", "trial": t, "got": got, "right": got == "fail"})
    s = study_stats(results)
    assert s["repeatability"] == 0.95 and s["effectiveness"] == 0.95 and s["effectiveness_grade"] == "acceptable"
    assert s["miss_rate"] == round(1 / 30, 4) and s["miss_grade"] == "marginal"
    assert s["false_alarm_rate"] == 0 and s["false_alarm_grade"] == "acceptable"
    assert s["kappa"] == round((59 / 60 - 0.5) / 0.5, 4) and s["kappa_grade"] == "good"
    assert s["missed"] == ["b0"] and s["inconsistent"] == ["b0"]
    assert s["effectiveness_ci"][0] < 0.95 < s["effectiveness_ci"][1]


@pytest.fixture
def station(tmp_path):
    cfg = {"process": {"db_path": str(tmp_path / "p.db"), "machine_id": "imm_1"}, "cameras": [{"id": "top"}],
           "inspection": {"audit": {"dir": str(tmp_path / "audit"), "key_file": str(tmp_path / "k")}},
           "console": {"users_file": str(tmp_path / "u.json"), "status_path": str(tmp_path / "live" / "status.json")},
           "check_parts": {"every_h": 8, "masters": [{"name": "good master", "expect": "pass"},
                                                     {"name": "limit: short shot", "expect": "fail"}]}}
    users = UserStore(tmp_path / "u.json")
    users.add("om", PASSWORD, "operator")
    users.add("asha", PASSWORD, "QA")
    store = ProcessStore(tmp_path / "p.db")
    app = create_app(cfg)

    def client(name):
        c = TestClient(app, headers=HEADERS)
        assert c.post("/api/login", json={"name": name, "password": PASSWORD}).status_code == 200
        return c

    def judge(verdict, n=[0]):
        n[0] += 1
        now = time.time()
        store.save_cycle(ProcessCycle(f"k{n[0]}", "imm_1", n[0], now - 1, now), {"a": 1.0})
        store.save_inspection(InspectionRecord(f"v{n[0]}", "top", now + 0.001 * n[0], verdict, cycle_id=f"k{n[0]}"))
    return cfg, tmp_path, client, judge


def _alarm_titles(c):
    return [a["title"] for a in c.get("/api/state").json()["alarms"]]


def test_a_check_part_run_that_passes_a_limit_sample_raises_a_critical_alarm(station):
    cfg, tmp_path, client, judge = station
    operator = client("om")
    assert "Check parts due" in _alarm_titles(operator)
    r = operator.post("/api/verification/check", json={})
    assert r.status_code == 200
    assert operator.post("/api/verification/check", json={}).status_code == 409      # one run at a time
    time.sleep(0.01)
    judge("pass")
    judge("pass")                                                                     # the limit sample passed
    for _ in range(2):                                                                # recorded once, however often seen
        ver = operator.get("/api/verification").json()
    run = ver["runs"][0]
    assert run["status"] == "done" and run["summary"]["missed_defects"] == ["limit: short shot"]
    assert "A limit sample was passed" in _alarm_titles(operator)
    audit = [json.loads(x) for f in (tmp_path / "audit").glob("*.jsonl") for x in f.read_text().splitlines()]
    assert [a["what"] for a in audit if a.get("record") == "person_action"] == ["check_run_start", "check_run_result"]
    operator.post("/api/verification/check", json={})
    time.sleep(0.01)
    judge("pass")
    judge("fail")
    ver = operator.get("/api/verification").json()
    assert ver["runs"][0]["summary"]["passed"] and not ver["due"]
    titles = _alarm_titles(operator)
    assert "A limit sample was passed" not in titles and "Check parts due" not in titles


def test_a_gauge_study_is_for_quality_and_needs_enough_parts(station):
    cfg, tmp_path, client, judge = station
    samples = [{"name": f"part {i}", "expect": "pass" if i < 6 else "fail"} for i in range(12)]
    assert client("om").post("/api/verification/study", json={"samples": samples, "reason": "MSA"}).status_code == 403
    qa = client("asha")
    few = qa.post("/api/verification/study", json={"samples": samples[:5], "trials": 3, "reason": "MSA"})
    assert few.status_code == 409 and "10 parts" in few.json()["detail"]
    bad = qa.post("/api/verification/study", json={"samples": [{"name": "a", "expect": "ok"}] * 12, "reason": "MSA"})
    assert bad.status_code == 409
    r = qa.post("/api/verification/study", json={"samples": samples, "trials": 2, "reason": "yearly MSA"})
    assert r.status_code == 200
    time.sleep(0.01)
    for t in range(2):
        for i in range(12):
            judge("pass" if i < 6 else "fail")
    run = qa.get(f"/api/verification/{r.json()['id']}").json()
    assert run["status"] == "done", [(x["name"], x["trial"], x["got"]) for x in run["results"]]
    assert run["stats"]["effectiveness"] == 1.0 and run["stats"]["kappa"] == 1.0
    page = qa.get(f"/report/study/{r.json()['id']}.html")
    assert page.status_code == 200 and "Attribute gauge study" in page.text and "100.0%" in page.text


def test_runs_are_listed_newest_first_even_within_one_second(tmp_path):
    from src.operations.verification import Runs

    runs = Runs(tmp_path)
    ids = []
    for _ in range(6):
        run = runs.start("check", [{"name": "a", "expect": "pass"}], by="om")
        run["status"] = "done"
        runs.save(run)
        ids.append(run["id"])
    assert [r["id"] for r in runs.all()] == ids[::-1]
