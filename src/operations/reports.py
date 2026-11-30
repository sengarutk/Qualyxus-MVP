"""Shift report and exports, from the same records the console shows.

* **Shift report**: what a shift produced and why parts were rejected, how the process ran,
  what people changed, and whether the record is intact. One page, printable, self-contained
  (``shift_report_html``), or as data (``shift_report``).
* **Exports** for SPC and quality systems, as CSV: one row per part (verdict per view, defect
  names) and one row per machine cycle (the process signals and the part's verdict).

Shifts are set in ``reports.shifts`` as local start times, e.g. 06:00, 14:00 and 22:00.
"""
from __future__ import annotations

import csv
import datetime as dt
import html
import io
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

DEFAULT_SHIFTS = [{"name": "Morning", "start": "06:00"}, {"name": "Afternoon", "start": "14:00"},
                  {"name": "Night", "start": "22:00"}]
PEOPLE = {"changeover": "Changeover", "model_promote": "Model promoted", "model_rollback": "Model rolled back",
          "model_approve": "Retraining approved", "model_reject": "Retraining rejected", "teach_start": "Collecting started",
          "teach_stop": "Collecting stopped", "train_request": "Training asked for", "teach_images": "Images added",
          "action_approve": "Correction approved", "action_close": "Action closed", "action_reject": "Correction rejected",
          "baseline_reset": "Baseline reset", "job_cancel": "Training cancelled", "check_part": "Check part"}


# ---------------------------------------------------------------------- shifts
def _local(ts: float) -> dt.datetime:
    """The station's local time, with its offset (exports go to other systems)."""
    return dt.datetime.fromtimestamp(ts, tz=dt.UTC).astimezone()


def _shifts(cfg: dict[str, Any]) -> list[tuple[str, int]]:
    out = []
    for s in (cfg.get("reports") or {}).get("shifts") or DEFAULT_SHIFTS:
        h, m = (int(x) for x in str(s["start"]).split(":"))
        out.append((str(s.get("name") or s["start"]), h * 60 + m))
    return sorted(out, key=lambda x: x[1])


def shift_window(cfg: dict[str, Any], now: float | None = None, back: int = 0) -> tuple[str, float, float]:
    """(name, start, end) of the shift running at ``now``, or ``back`` shifts before it."""
    now = time.time() if now is None else now
    shifts = _shifts(cfg)
    local = _local(now)
    starts = []
    for day in (-2, -1, 0, 1):
        base = (local + dt.timedelta(days=day)).replace(hour=0, minute=0, second=0, microsecond=0)
        starts += [(name, (base + dt.timedelta(minutes=minute)).timestamp()) for name, minute in shifts]
    starts.sort(key=lambda x: x[1])
    current = max(i for i, (_, ts) in enumerate(starts) if ts <= now)
    i = current - back
    return starts[i][0], starts[i][1], starts[i + 1][1]


# ---------------------------------------------------------------------- report
def _cycles(data, start: float, end: float) -> list[dict[str, Any]]:
    if data.store is None:
        return []
    rows = data.store._query(
        "SELECT cycle_id, machine_id, sequence, end_ts, features FROM process_cycles "
        "WHERE complete = 1 AND end_ts >= ? AND end_ts < ? ORDER BY end_ts", (start, end))
    return [{"cycle_id": r["cycle_id"], "machine": r["machine_id"], "sequence": r["sequence"], "ts": float(r["end_ts"]),
             "features": json.loads(r["features"])} for r in rows]


def _spec_limits(data) -> dict[str, dict[str, float]]:
    from src.process.simulator import INJECTION_MOLDING_SPEC_LIMITS

    given = (data.cfg.get("process") or {}).get("spec_limits") or {}
    return {**(INJECTION_MOLDING_SPEC_LIMITS if data.simulated else {}), **given}


def _process(data, cycles: list[dict[str, Any]]) -> list[dict[str, Any]]:
    from src.console.data import BASELINE_CYCLES, SIGNALS, _robust

    spec, out = _spec_limits(data), []
    for machine in data.machines:
        mine = [c for c in cycles if c["machine"] == machine]
        base = [c["features"] for c in data._cycles(BASELINE_CYCLES, newest=False, machine=machine)]
        signals = []
        for signal, (label, unit, _) in SIGNALS.items():
            values = np.array([c["features"][signal] for c in mine if signal in c["features"]], dtype=float)
            ref = np.array([b[signal] for b in base if signal in b], dtype=float)
            if values.size == 0:
                continue
            row: dict[str, Any] = {"signal": label, "unit": unit, "n": int(values.size),
                                   "mean": round(float(values.mean()), 3), "min": round(float(values.min()), 3),
                                   "max": round(float(values.max()), 3)}
            if ref.size >= 20:
                centre, sigma = _robust(ref)
                row["beyond_3_sigma"] = int(np.sum(np.abs(values - centre) > 3 * sigma))
            limits = spec.get(signal) or {}
            if values.size >= 30 and float(values.std(ddof=1)) > 0 and limits:
                sides = [limits["max"] - values.mean() if "max" in limits else None,
                         values.mean() - limits["min"] if "min" in limits else None]
                row["cpk"] = round(float(min(s for s in sides if s is not None) / (3 * values.std(ddof=1))), 2)
            signals.append(row)
        out.append({"machine": machine, "cycles": len(mine), "signals": signals})
    return out


def checks_summary(data, start: float, end: float) -> list[dict[str, Any]]:
    """Per rule check: how often it failed, and its measured values against its own limits."""
    if data.store is None:
        return []
    groups: dict[tuple[str, str], list[Any]] = {}
    for r in data.store.measurements_between(start, end):
        groups.setdefault((r["recipe"] or "", r["name"]), []).append(r)
    out = []
    for (recipe, name), rows in sorted(groups.items()):
        values = np.array([r["value"] for r in rows if r["value"] is not None], dtype=float)
        low, high = rows[-1]["low"], rows[-1]["high"]
        row: dict[str, Any] = {"recipe": recipe, "name": name, "type": rows[-1]["type"], "unit": rows[-1]["unit"],
                               "n": len(rows), "failed": sum(1 for r in rows if not r["ok"]), "low": low, "high": high}
        if values.size:
            row.update(mean=round(float(values.mean()), 4), min=round(float(values.min()), 4), max=round(float(values.max()), 4))
        if values.size >= 30 and float(values.std(ddof=1)) > 0 and rows[-1]["type"] == "measure" and (low is not None or high is not None):
            sides = [s for s in (high - values.mean() if high is not None else None,
                                 values.mean() - low if low is not None else None) if s is not None]
            row["cpk"] = round(float(min(sides) / (3 * values.std(ddof=1))), 2)
        out.append(row)
    return out


def measurements_csv(data, start: float, end: float) -> str:
    out = io.StringIO()
    w = csv.writer(out)
    w.writerow(["time", "cycle_id", "cavity", "camera", "product", "check", "type", "value", "unit", "low", "high", "ok"])
    for r in (data.store.measurements_between(start, end) if data.store is not None else []):
        w.writerow([_local(r["ts"]).isoformat(timespec="seconds"), r["cycle_id"] or "", r["cavity"], r["camera_id"],
                    r["recipe"] or "", r["name"], r["type"], "" if r["value"] is None else round(r["value"], 5),
                    r["unit"] or "", "" if r["low"] is None else r["low"], "" if r["high"] is None else r["high"], r["ok"]])
    return out.getvalue()


def _people(data, start: float, end: float) -> list[dict[str, Any]]:
    rows = [r for r in data._audit_lines(20000) if r.get("record") == "person_action" and start <= float(r.get("ts") or 0) < end]
    return [{"ts": r["ts"], "what": PEOPLE.get(r.get("what"), str(r.get("what", "")).replace("_", " ").capitalize()),
             "target": r.get("target"), "by": r.get("by"), "role": r.get("role"), "reason": r.get("reason")}
            for r in sorted(rows, key=lambda r: r["ts"])]


def shift_report(data, start: float, end: float, *, name: str = "") -> dict[str, Any]:
    parts = sorted((p for p in data.parts(window_s=max(0.0, end - start) + 1.0, now=end) if start <= p["ts"] < end),
                   key=lambda p: p["ts"])
    counts = {v: sum(p["verdict"] == v for p in parts) for v in ("pass", "fail", "not_inspected", "incomplete")}
    judged = counts["pass"] + counts["fail"]
    types: dict[str, int] = {}
    for p in parts:
        if p["verdict"] == "fail":
            for t in p["defect_types"] or ["unnamed"]:
                types[t] = types.get(t, 0) + 1
    views = {c: {"camera": c, "judged": 0, "rejects": 0} for c in data.cameras}
    for p in parts:
        for camera, verdict in p["views"].items():
            if camera in views and verdict in ("pass", "fail"):
                views[camera]["judged"] += 1
                views[camera]["rejects"] += verdict == "fail"
    hours: dict[int, dict[str, Any]] = {}
    for p in parts:
        h = int(p["ts"] // 3600 * 3600)
        row = hours.setdefault(h, {"hour": h, "parts": 0, "rejects": 0, "not_inspected": 0})
        row["parts"] += 1
        row["rejects"] += p["verdict"] == "fail"
        row["not_inspected"] += p["verdict"] in ("not_inspected", "incomplete")
    cycles = _cycles(data, start, end)
    chain = data.verify(max_age_s=60.0)
    process = (data.cfg.get("process") or {})
    return {"title": f"Shift report{': ' + name if name else ''}", "line": process.get("line_id") or "Line",
            "start": start, "end": end, "generated": time.time(),
            "parts": {"total": len(parts), **counts, "first_pass_yield": round(counts["pass"] / judged, 5) if judged else None,
                      "audited": sum(p["audited"] for p in parts)},
            "rejects_by_defect": sorted(({"defect": k, "parts": v} for k, v in types.items()), key=lambda r: -r["parts"]),
            "rejects_by_view": list(views.values()), "hours": [hours[h] for h in sorted(hours)],
            "process": _process(data, cycles), "machine_health": [
                {k: c[k] for k in ("machine", "component", "status", "health", "cycles_to_act")} for c in data.health()],
            "people": _people(data, start, end), "checks": checks_summary(data, start, end),
            "audit": {"ok": chain.get("ok"), "records": chain.get("records"), "error": chain.get("error")}}


# ---------------------------------------------------------------------- HTML
def _t(ts: float, fmt: str = "%d %b %Y %H:%M") -> str:
    return _local(ts).strftime(fmt)


def _pct(v: float | None) -> str:
    return "–" if v is None else f"{v * 100:.1f}%"


def shift_report_html(report: dict[str, Any]) -> str:
    e, p = html.escape, report["parts"]
    def table(head: list[str], rows: list[list[Any]]) -> str:
        if not rows:
            return '<p class="m">None.</p>'
        return ("<table><tr>" + "".join(f"<th>{e(h)}</th>" for h in head) + "</tr>" +
                "".join("<tr>" + "".join(f"<td>{e(str(c))}</td>" for c in r) + "</tr>" for r in rows) + "</table>")
    process = "".join(
        f"<h3>{e(m['machine'])}: {m['cycles']} cycles</h3>" + table(
            ["Signal", "Mean", "Min", "Max", "Beyond 3σ of healthy", "Cpk"],
            [[f"{s['signal']} ({s['unit']})", s["mean"], s["min"], s["max"], s.get("beyond_3_sigma", "–"), s.get("cpk", "–")]
             for s in m["signals"]]) for m in report["process"])
    audit = report["audit"]
    body = f"""<h1>{e(report['title'])}</h1>
<p class="m">{e(report['line'])} · {_t(report['start'])} to {_t(report['end'], '%H:%M')} · made {_t(report['generated'])}</p>
<div class="k"><div><b>{p['total']}</b>parts</div><div><b>{_pct(p['first_pass_yield'])}</b>first-pass yield</div>
<div><b>{p['fail']}</b>rejected</div><div><b>{p['not_inspected'] + p['incomplete']}</b>not fully inspected</div>
<div><b>{'Intact' if audit['ok'] else 'BROKEN' if audit['ok'] is False else '–'}</b>audit trail</div></div>
<p class="m">First-pass yield counts parts the cameras judged. Parts not fully inspected are never counted as good.</p>
<h2>Why parts were rejected</h2>{table(["Defect", "Parts"], [[r["defect"].replace("_", " "), r["parts"]] for r in report["rejects_by_defect"]])}
<h2>Rejects by camera view</h2>{table(["View", "Judged", "Rejected"], [[v["camera"], v["judged"], v["rejects"]] for v in report["rejects_by_view"]])}
<h2>Hour by hour</h2>{table(["Hour", "Parts", "Rejected", "Not fully inspected"], [[_t(h["hour"], "%H:00"), h["parts"], h["rejects"], h["not_inspected"]] for h in report["hours"]])}
<h2>Process</h2>{process or '<p class="m">No machine cycles.</p>'}
{"<h2>Rule checks</h2>" + table(["Product", "Check", "Parts", "Failed", "Mean", "Range", "Limits", "Cpk"], [[c["recipe"], c["name"], c["n"], c["failed"], f"{c.get('mean', '–')} {c['unit'] or ''}", f"{c.get('min', '–')} to {c.get('max', '–')}", f"{c['low'] if c['low'] is not None else ''} to {c['high'] if c['high'] is not None else ''}", c.get("cpk", "–")] for c in report["checks"]]) if report["checks"] else ""}
<h2>Machine health at the end of the shift</h2>{table(["Machine", "Component", "Status", "Health", "Cycles to act"], [[h["machine"], h["component"], h["status"], h["health"], h["cycles_to_act"] or "–"] for h in report["machine_health"]])}
<h2>What people changed</h2>{table(["Time", "What", "On", "By", "Reason"], [[_t(r["ts"], "%H:%M"), r["what"], r["target"] or "", f"{r['by']} ({r['role']})" if r.get("role") else r["by"], r["reason"] or ""] for r in report["people"]])}
<p class="m">Audit trail: {e(f"{audit['records']} records, every link and signature valid" if audit['ok'] else (audit.get('error') or 'not checked'))}.</p>"""
    return f"""<!doctype html><html lang="en"><meta charset="utf-8"><title>{e(report['title'])}</title>
<style>body{{font:14px/1.45 system-ui,sans-serif;color:#1b1f24;max-width:960px;margin:24px auto;padding:0 16px}}
h1{{font-size:22px;margin:0}} h2{{font-size:16px;margin:22px 0 6px;border-bottom:1px solid #ccd}} h3{{font-size:14px;margin:12px 0 4px}}
.m{{color:#5a6270}} table{{border-collapse:collapse;width:100%}} th,td{{text-align:left;padding:4px 8px;border-bottom:1px solid #e3e6ea}}
.k{{display:flex;gap:12px;margin:14px 0}} .k div{{flex:1;border:1px solid #d6dae0;border-radius:6px;padding:8px}} .k b{{display:block;font-size:20px}}
@media print{{body{{margin:0}} h2{{break-after:avoid}}}}</style>{body}</html>"""


# ---------------------------------------------------------------------- CSV
def parts_csv(data, start: float, end: float) -> str:
    parts = sorted((p for p in data.parts(window_s=max(0.0, end - start) + 1.0, now=end) if start <= p["ts"] < end),
                   key=lambda p: p["ts"])
    out = io.StringIO()
    w = csv.writer(out)
    w.writerow(["time", "machine", "cycle_id", "cavity", "part_code", "verdict", "defects", "audited",
                *[f"view_{c}" for c in data.cameras]])
    for p in parts:
        w.writerow([_local(p["ts"]).isoformat(timespec="seconds"), p["machine_id"] or "", p["cycle_id"] or "",
                    p["cavity"] if p["cavity"] is not None else "", p.get("part_code") or "", p["verdict"],
                    ";".join(p["defect_types"]),
                    int(p["audited"]), *[p["views"].get(c, "") for c in data.cameras]])
    return out.getvalue()


def cycles_csv(data, start: float, end: float) -> str:
    from src.console.data import SIGNALS

    verdicts: dict[str, str] = {}
    for p in data.parts(window_s=max(0.0, end - start) + 1.0, now=end):
        if p["cycle_id"]:
            verdicts[p["cycle_id"]] = p["verdict"] if verdicts.get(p["cycle_id"]) != "fail" else "fail"
    out = io.StringIO()
    w = csv.writer(out)
    w.writerow(["time", "machine", "cycle_id", "sequence", *[f"{SIGNALS[s][0]} ({SIGNALS[s][1]})" for s in SIGNALS], "part_verdict"])
    for c in _cycles(data, start, end):
        w.writerow([_local(c["ts"]).isoformat(timespec="seconds"), c["machine"], c["cycle_id"], c["sequence"],
                    *[round(c["features"][s], 4) if s in c["features"] else "" for s in SIGNALS], verdicts.get(c["cycle_id"], "")])
    return out.getvalue()


def save_report(report: dict[str, Any], folder: str | Path) -> Path:
    """Keep a finished shift's report beside the data, as HTML and JSON."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    stem = folder / f"shift_{_t(report['start'], '%Y%m%d_%H%M')}"
    stem.with_suffix(".json").write_text(json.dumps(report, indent=1, default=str), encoding="utf-8")
    stem.with_suffix(".html").write_text(shift_report_html(report), encoding="utf-8")
    return stem.with_suffix(".html")


class ShiftArchiver:
    """Keeps each finished shift's report in ``reports.dir`` (default data/reports/shifts)."""

    def __init__(self, cfg: dict[str, Any], *, data=None, every_s: float = 300.0):
        import threading

        self.cfg = cfg
        self.folder = Path((cfg.get("reports") or {}).get("dir", "data/reports/shifts"))
        if data is None:
            from src.console.data import ConsoleData
            data = ConsoleData(cfg)
        self.data = data
        self.every_s = float(every_s)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def run_once(self, now: float | None = None) -> Path | None:
        now = time.time() if now is None else now
        name, start, end = shift_window(self.cfg, now=now, back=1)
        target = self.folder / f"shift_{_t(start, '%Y%m%d_%H%M')}.html"
        if target.exists() or now < end + 120.0:      # the last parts of the shift have settled
            return None
        return save_report(shift_report(self.data, start, end, name=name), self.folder)

    def start(self) -> None:
        import threading

        self._thread = threading.Thread(target=self._run, name="shift-reports", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=10.0)

    def _run(self) -> None:
        import logging

        while not self._stop.wait(self.every_s):
            try:
                saved = self.run_once()
                if saved:
                    logging.getLogger("QualyxusReports").info("[Reports] Shift report kept: %s", saved)
            except Exception as e:
                logging.getLogger("QualyxusReports").error("[Reports] %s", e, exc_info=True)
