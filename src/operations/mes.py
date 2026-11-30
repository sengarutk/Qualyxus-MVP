"""Every part's result to the plant's MES or ERP, by HTTPS POST, without losing any.

Parts are read back from the station's own records once they have settled (every view in,
or given up on), sent in order and in batches, and the position is saved only after the
receiver said yes. If it is down, they wait and go when it is back, also across a restart.
Each part carries a ``key`` that is the same every time, so a receiver can ignore a repeat.

    mes:
      url: "https://mes.plant.local/qualyxus/parts"
      token_env: QUALYXUS_MES_TOKEN      # sent as "Authorization: Bearer ..."
      secret_env: QUALYXUS_MES_SECRET    # signs the body: X-Qualyxus-Signature: sha256=<hex HMAC>

An MES can also pull: GET /export/parts.csv or /api/report/shift on the console, with the
console's read token (QUALYXUS_API_TOKEN).
"""
from __future__ import annotations

import hashlib
import hmac
import json
import logging
import os
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

logger = logging.getLogger("QualyxusMES")

SCHEMA = "qualyxus.parts.v1"
MAX_BACKFILL_S = 24 * 3600.0


def part_key(p: dict[str, Any]) -> str:
    return f"{p['cycle_id']}#{p['cavity'] or 0}" if p.get("cycle_id") else f"unlinked@{p['ts']:.3f}"


class MesPusher:
    def __init__(self, cfg: dict[str, Any], *, state_path: str | Path = "data/live/mes.json", data=None, post=None):
        mes = cfg.get("mes") or {}
        self.url = mes.get("url")
        self.token = os.getenv(mes.get("token_env") or "QUALYXUS_MES_TOKEN") or None
        self.secret = (os.getenv(mes.get("secret_env") or "QUALYXUS_MES_SECRET") or "").encode() or None
        self.every_s = float(mes.get("every_s", 10.0))
        self.batch = int(mes.get("batch", 200))
        self.settle_s = float(mes.get("settle_s", float((cfg.get("inspection") or {}).get("view_timeout_s", 5.0)) + 10.0))
        self.station = str((cfg.get("process") or {}).get("line_id") or "Qualyxus")
        self.state_path = Path(state_path)
        if data is None:
            from src.console.data import ConsoleData
            data = ConsoleData(cfg)
        self.data = data
        self._post = post or self._http_post
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        if self.url and not str(self.url).startswith("https://") and not mes.get("allow_http"):
            raise ValueError("mes.url must be https:// (or set mes.allow_http for a closed plant network)")

    def state(self) -> dict[str, Any]:
        try:
            return json.loads(self.state_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}

    def _save(self, state: dict[str, Any]) -> None:
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(state), encoding="utf-8")
        tmp.replace(self.state_path)

    def _http_post(self, body: bytes) -> int:
        headers = {"Content-Type": "application/json", "User-Agent": "Qualyxus-station"}
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        if self.secret:
            headers["X-Qualyxus-Signature"] = "sha256=" + hmac.new(self.secret, body, hashlib.sha256).hexdigest()
        request = urllib.request.Request(str(self.url), data=body, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(request, timeout=10) as response:   # noqa: S310 (https enforced above)
                return int(response.status)
        except urllib.error.HTTPError as e:
            return int(e.code)

    def pending(self, now: float) -> list[dict[str, Any]]:
        state = self.state()
        cursor = float(state.get("cursor_ts") or (now - self.settle_s - 60.0))
        cursor = max(cursor, now - MAX_BACKFILL_S)
        sent = set(state.get("sent_at_cursor") or [])
        ready = now - self.settle_s
        parts = self.data.parts(window_s=max(60.0, ready - cursor + 60.0), now=ready)
        out = [p for p in parts if (p["ts"] > cursor or (p["ts"] == cursor and part_key(p) not in sent))
               and p["ts"] <= ready and p["verdict"] is not None]
        return sorted(out, key=lambda p: (p["ts"], part_key(p)))

    def run_once(self, now: float | None = None) -> dict[str, Any]:
        if not self.url:
            return {"sent": 0}
        now = time.time() if now is None else now
        state = self.state()
        waiting = self.pending(now)
        if not waiting:
            self._save({**state, "checked": now, "backlog": 0})
            return {"sent": 0}
        chunk = waiting[: self.batch]
        body = json.dumps({"schema": SCHEMA, "station": self.station, "sent": now, "parts": [
            {"key": part_key(p), "ts": p["ts"],
             "time": time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime(p["ts"])),
             "machine": p["machine_id"], "cycle_id": p["cycle_id"], "cavity": p["cavity"],
             "part_code": p.get("part_code"), "verdict": p["verdict"],
             "defects": p["defect_types"], "views": p["views"], "audited": p["audited"]} for p in chunk]}).encode()
        try:
            code = self._post(body)
        except (OSError, ValueError) as e:
            code, error = 0, str(e)
        else:
            error = f"HTTP {code}"
        if 200 <= code < 300:
            last = chunk[-1]["ts"]
            keys = [part_key(p) for p in chunk if p["ts"] == last]
            if last == state.get("cursor_ts"):
                keys = sorted(set(keys) | set(state.get("sent_at_cursor") or []))
            self._save({"cursor_ts": last, "sent_at_cursor": keys, "last_ok": now, "checked": now,
                        "backlog": len(waiting) - len(chunk), "sent_total": int(state.get("sent_total", 0)) + len(chunk)})
            return {"sent": len(chunk), "backlog": len(waiting) - len(chunk)}
        logger.error("[MES] %d parts not delivered (%s); they will be sent when it answers", len(waiting), error)
        self._save({**state, "checked": now, "backlog": len(waiting), "last_error": error, "last_error_ts": now,
                    "oldest_waiting": waiting[0]["ts"]})
        return {"sent": 0, "error": error, "backlog": len(waiting)}

    def start(self) -> None:
        if not self.url:
            return
        self._thread = threading.Thread(target=self._run, name="mes", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=15.0)

    def _run(self) -> None:
        while not self._stop.wait(self.every_s):
            try:
                result = self.run_once()
                while result.get("sent") and result.get("backlog") and not self._stop.is_set():
                    result = self.run_once()      # catch up after an outage, batch by batch
            except Exception as e:
                logger.error("[MES] %s", e, exc_info=True)
