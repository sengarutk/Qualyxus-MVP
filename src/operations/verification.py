"""Proving the inspection works: check-part runs and an attribute gauge study.

**Check parts.** Known good parts and limit samples (bad parts at the edge of acceptable),
listed in ``check_parts.masters``, run through the station at the start of a shift or every
``every_h`` hours. The run passes only if each gave the expected verdict. A limit sample that
passed means the station would pass that defect: a critical alarm until a run passes again.

**Attribute gauge study** (MSA, attribute agreement as in AIAG MSA, 4th edition): parts with a
known reference verdict, typically 30 to 50 with good, bad and borderline ones, each judged
``trials`` times. It reports how often the station agrees with itself (repeatability) and
with the reference (effectiveness), the miss rate (bad parts passed), the false-alarm rate
(good parts rejected) and Cohen's kappa, against the usual acceptance limits.

A run is an ordered list of samples. A sample with a ``code`` is matched to the part carrying
that code (in any order); otherwise the parts judged after the run started are taken in order,
so nothing else may pass the cameras during the run. A part not fully inspected counts as a
wrong result.
"""
from __future__ import annotations

import json
import math
import os
import re
import time
import uuid
from pathlib import Path
from typing import Any

KINDS = ("check", "study")
# AIAG MSA (4th ed.) attribute agreement: acceptable / marginal limits.
EFFECTIVENESS = (0.90, 0.80)
MISS_RATE = (0.02, 0.05)
FALSE_ALARM = (0.05, 0.10)
KAPPA_GOOD = 0.75
_NAME = re.compile(r"^[^\x00-\x1f]{1,80}$")


def _atomic(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data, indent=1), encoding="utf-8")
    tmp.replace(path)


def samples_from(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out, names = [], set()
    for i, s in enumerate(items or []):
        name, expect = str(s.get("name") or "").strip(), s.get("expect")
        if not _NAME.match(name) or name in names:
            raise ValueError(f"sample {i + 1}: each needs its own name")
        if expect not in ("pass", "fail"):
            raise ValueError(f"sample {name}: expect is pass or fail")
        names.add(name)
        out.append({"name": name, "expect": expect, **({"code": str(s["code"]).strip()} if s.get("code") else {})})
    if not out:
        raise ValueError("list at least one sample")
    return out


class Runs:
    def __init__(self, folder: str | Path):
        self.folder = Path(folder)

    def start(self, kind: str, samples: list[dict[str, Any]], *, by: str, trials: int = 1, reason: str = "") -> dict[str, Any]:
        if kind not in KINDS:
            raise ValueError(kind)
        if not 1 <= trials <= 5:
            raise ValueError("between 1 and 5 trials")
        if any(r["status"] == "running" for r in self.all()):
            raise ValueError("another run is not finished; finish or cancel it first")
        samples = samples_from(samples)
        items = [{**s, "trial": t + 1} for t in range(trials) for s in samples]
        run = {"id": f"{time.strftime('%Y%m%d%H%M%S')}-{uuid.uuid4().hex[:4]}", "kind": kind, "items": items,
               "trials": trials, "by": by, "reason": reason, "started": time.time(), "status": "running"}
        _atomic(self.folder / f"{run['id']}.json", run)
        return run

    def all(self) -> list[dict[str, Any]]:
        out = []
        for p in sorted(self.folder.glob("*.json"), reverse=True) if self.folder.is_dir() else []:
            try:
                out.append(json.loads(p.read_text(encoding="utf-8")))
            except (OSError, ValueError):
                continue
        return sorted(out, key=lambda r: r.get("started", 0), reverse=True)   # names share a second

    def get(self, run_id: str) -> dict[str, Any] | None:
        return next((r for r in self.all() if r["id"] == run_id), None)

    def save(self, run: dict[str, Any]) -> None:
        _atomic(self.folder / f"{run['id']}.json", run)


def match(run: dict[str, Any], parts: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Each item of the run with the part that answered it (or none yet)."""
    after = sorted((p for p in parts if p["ts"] >= run["started"] and p.get("verdict")), key=lambda p: p["ts"])
    items = run["items"]
    codes = {x["code"] for x in items if x.get("code")}
    chosen: list[int | None] = [None] * len(items)
    used: set[int] = set()
    for k, item in enumerate(items):                        # samples with a code: the part that carries it
        if item.get("code"):
            chosen[k] = next((i for i, p in enumerate(after) if i not in used and p.get("part_code") == item["code"]), None)
            if chosen[k] is not None:
                used.add(chosen[k])
    free = iter(i for i, p in enumerate(after) if i not in used and p.get("part_code") not in codes)
    for k, item in enumerate(items):                        # the others: in the order they were judged
        if not item.get("code"):
            chosen[k] = next(free, None)
    out = []
    for item, idx in zip(items, chosen, strict=True):
        part = after[idx] if idx is not None else None
        got = part["verdict"] if part else None
        out.append({**item, "got": got, "part": f"{part['cycle_id']}#{part['cavity'] or 0}" if part and part["cycle_id"] else None,
                    "ts": part["ts"] if part else None, "right": None if got is None else got == item["expect"]})
    return out


def check_outcome(results: list[dict[str, Any]]) -> dict[str, Any]:
    done = all(r["got"] is not None for r in results)
    missed = [r["name"] for r in results if r["expect"] == "fail" and r["got"] == "pass"]
    wrong = [r["name"] for r in results if r["right"] is False]
    return {"complete": done, "passed": done and not wrong, "missed_defects": missed, "wrong": wrong,
            "answered": sum(r["got"] is not None for r in results), "items": len(results)}


def _kappa(pairs: list[tuple[str, str]]) -> float | None:
    if not pairs:
        return None
    n = len(pairs)
    po = sum(a == b for a, b in pairs) / n
    pe = sum((sum(a == c for a, _ in pairs) / n) * (sum(b == c for _, b in pairs) / n) for c in ("pass", "fail"))
    return None if pe >= 1 else round((po - pe) / (1 - pe), 4)


def study_stats(results: list[dict[str, Any]]) -> dict[str, Any]:
    """Attribute agreement of the station with itself and with the reference."""
    samples: dict[str, list[dict[str, Any]]] = {}
    for r in results:
        samples.setdefault(r["name"], []).append(r)
    answered = {k: v for k, v in samples.items() if all(x["got"] is not None for x in v)}
    good = [k for k, v in answered.items() if v[0]["expect"] == "pass"]
    bad = [k for k, v in answered.items() if v[0]["expect"] == "fail"]
    consistent = [k for k, v in answered.items() if len({x["got"] for x in v}) == 1]
    effective = [k for k, v in answered.items() if all(x["got"] == x["expect"] for x in v)]
    bad_trials = [x for k in bad for x in answered[k]]
    good_trials = [x for k in good for x in answered[k]]
    miss = sum(x["got"] == "pass" for x in bad_trials) / len(bad_trials) if bad_trials else None
    alarm = sum(x["got"] != "pass" for x in good_trials) / len(good_trials) if good_trials else None
    n = len(answered)
    eff = len(effective) / n if n else None

    def grade(value, limits, lower_better):
        if value is None:
            return None
        ok, marginal = limits
        if lower_better:
            return "acceptable" if value <= ok else "marginal" if value <= marginal else "unacceptable"
        return "acceptable" if value >= ok else "marginal" if value >= marginal else "unacceptable"

    def ci(k: int, m: int) -> list[float] | None:      # Wilson 95% interval: with 30 parts it is wide
        if not m:
            return None
        p, z = k / m, 1.96
        centre, half = (p + z * z / (2 * m)) / (1 + z * z / m), z * math.sqrt(p * (1 - p) / m + z * z / (4 * m * m)) / (1 + z * z / m)
        return [round(max(0.0, centre - half), 4), round(min(1.0, centre + half), 4)]

    kappa = _kappa([(x["got"], x["expect"]) for v in answered.values() for x in v])
    return {"samples": len(samples), "answered": n, "good_samples": len(good), "bad_samples": len(bad),
            "repeatability": round(len(consistent) / n, 4) if n else None, "repeatability_ci": ci(len(consistent), n),
            "effectiveness": round(eff, 4) if eff is not None else None, "effectiveness_ci": ci(len(effective), n),
            "effectiveness_grade": grade(eff, EFFECTIVENESS, False),
            "miss_rate": round(miss, 4) if miss is not None else None, "miss_grade": grade(miss, MISS_RATE, True),
            "false_alarm_rate": round(alarm, 4) if alarm is not None else None,
            "false_alarm_grade": grade(alarm, FALSE_ALARM, True),
            "kappa": kappa, "kappa_grade": None if kappa is None else "good" if kappa >= KAPPA_GOOD else "poor",
            "inconsistent": sorted(set(answered) - set(consistent)),
            "missed": sorted({x["name"] for x in bad_trials if x["got"] == "pass"}),
            "false_alarms": sorted({x["name"] for x in good_trials if x["got"] != "pass"})}


def study_html(view: dict[str, Any]) -> str:
    """The gauge study as a page to print and file."""
    import datetime as dt
    import html

    e, s = html.escape, view.get("stats") or study_stats(view["results"])
    pct = lambda x: "–" if x is None else f"{x * 100:.1f}%"      # noqa: E731
    ci = lambda r: "" if not r else f" (95%: {r[0] * 100:.0f} to {r[1] * 100:.0f}%)"   # noqa: E731
    rows = "".join(f"<tr><td>{e(r['name'])}</td><td>{r['trial']}</td><td>{e(r['expect'])}</td><td>{e(r['got'] or '–')}</td>"
                   f"<td>{'' if r['right'] is None else 'yes' if r['right'] else '<b>no</b>'}</td></tr>" for r in view["results"])
    when = dt.datetime.fromtimestamp(view["started"], tz=dt.UTC).astimezone().strftime("%d %b %Y %H:%M")
    def line(label, value, grade, limit):
        return f"<tr><td>{label}</td><td><b>{value}</b></td><td>{e(grade or '–')}</td><td>{limit}</td></tr>"
    summary = "".join([
        line("Agreement with itself (repeatability)", pct(s["repeatability"]) + ci(s["repeatability_ci"]), None, ""),
        line("Agreement with the reference (effectiveness)", pct(s["effectiveness"]) + ci(s["effectiveness_ci"]),
             s["effectiveness_grade"], "≥ 90% acceptable, ≥ 80% marginal"),
        line("Miss rate (bad parts passed)", pct(s["miss_rate"]), s["miss_grade"], "≤ 2% acceptable, ≤ 5% marginal"),
        line("False-alarm rate (good parts rejected)", pct(s["false_alarm_rate"]), s["false_alarm_grade"],
             "≤ 5% acceptable, ≤ 10% marginal"),
        line("Kappa against the reference", "–" if s["kappa"] is None else f"{s['kappa']:.2f}", s["kappa_grade"], "≥ 0.75 good")])
    return f"""<!doctype html><html lang="en"><meta charset="utf-8"><title>Attribute gauge study</title>
<style>body{{font:14px/1.45 system-ui,sans-serif;max-width:900px;margin:24px auto;padding:0 16px;color:#1b1f24}}
table{{border-collapse:collapse;width:100%;margin:8px 0 18px}} td,th{{text-align:left;padding:4px 8px;border-bottom:1px solid #e3e6ea}}
.m{{color:#5a6270}}</style><h1>Attribute gauge study</h1>
<p class="m">Started {when} by {e(view['by'])} · {s['samples']} parts ({s['good_samples']} good, {s['bad_samples']} bad), {view['trials']} trials each ·
{s['answered']} of {s['samples']} parts answered on every trial · method: attribute agreement, AIAG MSA 4th edition</p>
<table><tr><th>Measure</th><th>Result</th><th>Grade</th><th>Limits</th></tr>{summary}</table>
<p>Passed a bad part: {e(', '.join(s['missed']) or 'none')}. Rejected a good part: {e(', '.join(s['false_alarms']) or 'none')}.
Not the same answer every trial: {e(', '.join(s['inconsistent']) or 'none')}.</p>
<p class="m">With few parts the intervals are wide: a study of 30 parts that agree on every trial shows at least 88.6% at 95% confidence.</p>
<h2>Every trial</h2><table><tr><th>Part</th><th>Trial</th><th>Reference</th><th>Station</th><th>Agrees</th></tr>{rows}</table></html>"""
