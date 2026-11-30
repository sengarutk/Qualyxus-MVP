"""Console routes added in stage 6: reports and exports, proving the inspection, products and jobs.

Kept out of create_app so each area reads on its own; they use the same sign-in, permission
and error handling (passed in as ``Context``).
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Callable

from fastapi import Body, FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse, Response

from src.operations import reports
from src.operations.rbac import Permission


@dataclass
class Context:
    cfg: dict[str, Any]
    data: Any
    actions: Any
    api: list
    may: Callable
    done: Callable
    found: Callable


def add_report_routes(app: FastAPI, ctx: Context) -> None:
    """Shift reports and CSV exports, for people and (by token) for an MES."""
    cfg, data, actions, api, may, done, found = ctx.cfg, ctx.data, ctx.actions, ctx.api, ctx.may, ctx.done, ctx.found  # noqa: F841
    def window(back: int | None, start: float | None, end: float | None) -> tuple[str, float, float]:
        if start is not None and end is not None:
            if not 0 < end - start <= 31 * 86400:
                raise HTTPException(status_code=400, detail="Choose a window of up to 31 days")
            return "", float(start), float(end)
        if back is None or not 0 <= back <= 90:
            raise HTTPException(status_code=400, detail="Say which shift: 0 is the current one")
        return reports.shift_window(cfg, back=back)

    @app.get("/api/shifts", dependencies=api)
    def shifts():
        return [dict(zip(("name", "start", "end"), reports.shift_window(cfg, back=b), strict=True)) | {"back": b}
                for b in range(0, 9)]

    @app.get("/api/report/shift", dependencies=api)
    def shift_report(back: int | None = 0, start: float | None = None, end: float | None = None):
        name, t0, t1 = window(back, start, end)
        return reports.shift_report(data, t0, t1, name=name)

    @app.get("/report/shift.html", dependencies=api)
    def shift_report_page(back: int | None = 0, start: float | None = None, end: float | None = None):
        name, t0, t1 = window(back, start, end)
        return HTMLResponse(reports.shift_report_html(reports.shift_report(data, t0, t1, name=name)))

    @app.get("/export/{what}.csv", dependencies=api)
    def export(what: str, back: int | None = 0, start: float | None = None, end: float | None = None):
        writers = {"parts": reports.parts_csv, "cycles": reports.cycles_csv, "measurements": reports.measurements_csv}
        if what not in writers:
            raise HTTPException(status_code=404)
        name, t0, t1 = window(back, start, end)
        text = writers[what](data, t0, t1)
        stamp = time.strftime("%Y%m%d_%H%M", time.localtime(t0))
        return Response(text, media_type="text/csv",
                        headers={"Content-Disposition": f'attachment; filename="qualyxus_{what}_{stamp}.csv"'})


def add_verification_routes(app: FastAPI, ctx: Context) -> None:
    """Check-part runs, gauge studies and the rule-check summary."""
    cfg, data, actions, api, may, done, found = ctx.cfg, ctx.data, ctx.actions, ctx.api, ctx.may, ctx.done, ctx.found  # noqa: F841
    @app.get("/api/verification", dependencies=api)
    def verification():
        return actions.verification()

    @app.get("/api/verification/{run_id}", dependencies=api)
    def verification_run(run_id: str):
        return found(actions.run_view(run_id))

    @app.get("/report/study/{run_id}.html", dependencies=api)
    def study_page(run_id: str):
        from src.operations.verification import study_html

        run = actions.run_view(run_id)
        if run is None or run["kind"] != "study":
            raise HTTPException(status_code=404)
        return HTMLResponse(study_html(run))

    @app.post("/api/verification/check")
    def start_check(body: dict = Body(default={}), person=may(Permission.RUN_CHECKS)):
        return done(actions.start_check, person, str(body.get("reason", "")))

    @app.post("/api/verification/study")
    def start_study(body: dict = Body(default={}), person=may(Permission.MANAGE_MODELS)):
        samples, trials = body.get("samples"), body.get("trials", 3)
        if not isinstance(samples, list) or not all(isinstance(s, dict) for s in samples) or not isinstance(trials, int):
            raise HTTPException(status_code=400, detail="List the parts, each with a name and pass or fail")
        return done(actions.start_study, person, samples, trials, str(body.get("reason", "")))

    @app.post("/api/verification/{run_id}/cancel")
    def cancel_run(run_id: str, body: dict = Body(default={}), person=may(Permission.RUN_CHECKS)):
        return done(actions.cancel_run, person, run_id, str(body.get("reason", "")))

    @app.get("/api/checks", dependencies=api)
    def checks():
        return reports.checks_summary(data, time.time() - 8 * 3600, time.time() + 60)


def add_product_routes(app: FastAPI, ctx: Context) -> None:
    """Products: changeover, teaching, training and recalibration jobs."""
    cfg, data, actions, api, may, done, found = ctx.cfg, ctx.data, ctx.actions, ctx.api, ctx.may, ctx.done, ctx.found  # noqa: F841
    @app.get("/api/products", dependencies=api)
    def products():
        return actions.products()

    @app.post("/api/products/{name}/run")
    def run_product(name: str, body: dict = Body(default={}), person=may(Permission.CHANGE_PRODUCT)):
        return done(actions.run_product, person, name, str(body.get("reason", "")))

    @app.post("/api/products/{name}/teach")
    def teach(name: str, body: dict = Body(default={}), person=may(Permission.MANAGE_MODELS)):
        try:
            target = int(body.get("target", 0))
        except (TypeError, ValueError):
            raise HTTPException(status_code=400, detail="Say how many good parts to collect") from None
        return done(actions.teach, person, name, target, str(body.get("reason", "")))

    @app.post("/api/teaching/stop")
    def stop_teaching(body: dict = Body(default={}), person=may(Permission.MANAGE_MODELS)):
        return done(actions.stop_teaching, person, str(body.get("reason", "")))

    @app.post("/api/products/{name}/images")
    def add_images(name: str, body: dict = Body(default={}), person=may(Permission.MANAGE_MODELS)):
        images = body.get("images")
        if not isinstance(images, list) or not images or not all(isinstance(i, str) for i in images):
            raise HTTPException(status_code=400, detail="Choose image files of good parts")
        return done(actions.add_images, person, name, body.get("view") or None, images, str(body.get("reason", "")))

    @app.get("/teach/{recipe}/{name}", dependencies=api)
    def teach_image(recipe: str, name: str):
        path = actions.teach_image(recipe, name)
        if path is None:
            raise HTTPException(status_code=404)
        return FileResponse(path)

    @app.post("/api/teach/{recipe}/remove")
    def remove_images(recipe: str, body: dict = Body(default={}), person=may(Permission.MANAGE_MODELS)):
        files = body.get("files")
        if not isinstance(files, list) or not files or not all(isinstance(f, str) for f in files):
            raise HTTPException(status_code=400, detail="Say which images")
        return done(actions.remove_images, person, recipe, files, str(body.get("reason", "")))

    @app.post("/api/products/{name}/train")
    def train(name: str, body: dict = Body(default={}), person=may(Permission.MANAGE_MODELS)):
        return done(actions.train, person, name, str(body.get("reason", "")))

    @app.post("/api/jobs/{job_id}/cancel")
    def cancel_job(job_id: str, body: dict = Body(default={}), person=may(Permission.MANAGE_MODELS)):
        return done(actions.cancel_job, person, job_id, str(body.get("reason", "")))
