"""Check-part runs and gauge studies in the console (see src/operations/verification.py)."""
from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any

from src.console.errors import ActionError
from src.operations import verification as v


class VerificationActions:
    """Mixed into ConsoleActions, which provides these."""

    cfg: dict[str, Any]
    data: Any

    def _reason(self, reason: str) -> str:
        raise NotImplementedError

    def _record(self, person, what: str, target: str, reason: str, **details) -> None:
        raise NotImplementedError

    @property
    def runs(self) -> v.Runs:
        return v.Runs(Path(self.data.status_path).with_name("runs"))

    @property
    def check_cfg(self) -> dict[str, Any]:
        return self.cfg.get("check_parts") or {}

    def _evaluate(self, run: dict[str, Any]) -> dict[str, Any]:
        window = max(60.0, time.time() - run["started"] + 120.0)
        results = v.match(run, self.data.parts(window_s=window))
        view = {**run, "results": results}
        if run["kind"] == "check":
            view["outcome"] = v.check_outcome(results)
            complete = view["outcome"]["complete"]
        else:
            view["stats"] = v.study_stats(results)
            complete = all(r["got"] is not None for r in results)
        if run["status"] == "running" and complete:
            self._finish(run, view)
            saved = self.runs.get(run["id"]) or run
            view.update({k: saved.get(k) for k in ("status", "finished", "summary")})
        return view

    def _finish(self, run: dict[str, Any], view: dict[str, Any]) -> None:
        marker = self.runs.folder / f"{run['id']}.recorded"
        try:
            os.close(os.open(marker, os.O_CREAT | os.O_EXCL | os.O_WRONLY))   # once, however many screens look
        except FileExistsError:
            return
        summary = view.get("outcome") or {k: view["stats"].get(k) for k in ("effectiveness", "miss_rate", "false_alarm_rate", "kappa")}
        if run["kind"] == "check":
            result = "passed" if summary["passed"] else "FAILED: " + ", ".join(summary["wrong"])
        else:
            result = ", ".join(f"{k} {val}" for k, val in summary.items())
        self._record((run["by"], run.get("role")), f"{run['kind']}_run_result", run["id"], result, **{
            k: val for k, val in summary.items() if not isinstance(val, list)})
        run.update(status="done", finished=time.time(), summary=summary)
        self.runs.save(run)

    def verification(self) -> dict[str, Any]:
        every = float(self.check_cfg.get("every_h", 24.0))
        runs = [self._evaluate(r) if r["status"] == "running" else r for r in self.runs.all()[:20]]
        checks = [r for r in runs if r["kind"] == "check" and r["status"] == "done"]
        last_pass = next((r for r in checks if (r.get("summary") or {}).get("passed")), None)
        due = bool(self.check_cfg.get("masters")) and (
            last_pass is None or time.time() - last_pass["finished"] > every * 3600)
        return {"masters": self.check_cfg.get("masters") or [], "every_h": every, "due": due,
                "last_passed": last_pass["finished"] if last_pass else None,
                "last_failed": checks[0] if checks and not (checks[0].get("summary") or {}).get("passed") else None,
                "runs": runs, "limits": {"effectiveness": v.EFFECTIVENESS, "miss_rate": v.MISS_RATE,
                                         "false_alarm_rate": v.FALSE_ALARM, "kappa": v.KAPPA_GOOD}}

    def run_view(self, run_id: str) -> dict[str, Any] | None:
        run = self.runs.get(run_id)
        if run is None:
            return None
        return self._evaluate(run) if run["status"] == "running" else {**run, **(
            {"results": v.match(run, self.data.parts(window_s=max(60.0, time.time() - run["started"] + 60.0)))})}

    def start_check(self, person, reason: str) -> dict[str, Any]:
        masters = self.check_cfg.get("masters") or []
        if not masters:
            raise ActionError("No check parts are set for this station (check_parts.masters)")
        return self._start(person, "check", masters, 1, reason.strip() or "check parts")

    def start_study(self, person, samples: list[dict[str, Any]], trials: int, reason: str) -> dict[str, Any]:
        return self._start(person, "study", samples, trials, self._reason(reason))

    def _start(self, person, kind: str, samples, trials: int, reason: str) -> dict[str, Any]:
        try:
            v.samples_from(samples)
            if kind == "study" and len(samples) < 10:
                raise ValueError("a gauge study needs at least 10 parts (30 to 50 is usual)")
            if not 1 <= trials <= 5:
                raise ValueError("between 1 and 5 trials")
            if any(r["status"] == "running" for r in self.runs.all()):
                raise ValueError("another run is not finished; finish or cancel it first")
            # Recorded first: if the trail cannot be written, the run does not start.
            self._record(person, f"{kind}_run_start", kind, reason, samples=len(samples), trials=trials)
            run = self.runs.start(kind, samples, by=person[0], trials=trials, reason=reason)
        except ValueError as e:
            raise ActionError(str(e)) from e
        run["role"] = person[1]
        self.runs.save(run)
        return {"ok": True, "id": run["id"]}

    def cancel_run(self, person, run_id: str, reason: str) -> dict[str, Any] | None:
        reason, run = self._reason(reason), self.runs.get(run_id)
        if run is None:
            return None
        if run["status"] != "running":
            raise ActionError(f"This run is already {run['status']}")
        self._record(person, f"{run['kind']}_run_cancel", run_id, reason)
        run.update(status="cancelled", finished=time.time())
        self.runs.save(run)
        return {"ok": True}
