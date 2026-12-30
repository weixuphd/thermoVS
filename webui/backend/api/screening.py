"""Virtual screening job endpoints (DB-backed, real state)."""

import os
import threading
from functools import lru_cache

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

router = APIRouter()

VALID_MODES = ("fast", "accurate", "ensemble")
_DEFAULT_CHECKPOINT = "checkpoints/thermomol_ddp/checkpoint_best.pt"
_DEFAULT_TARGET_CONFIG = "configs/targets/template.yaml"


class ScreenStart(BaseModel):
    model_id: int = 0
    library_path: str = ""
    checkpoint: str = _DEFAULT_CHECKPOINT
    # Target/pocket definition for the docking stage. Empty means "use the
    # repository template", so existing clients keep working unchanged.
    target_config: str = ""
    mode: str = "accurate"
    top_k: int = 500


def _get_session():
    """Open a session on the shared engine (see models.db_session)."""
    from webui.backend.models.db_session import get_session

    return get_session()


def _dispatch(job_id: int, req: "ScreenStart") -> str:
    """Hand the job to Celery, or to a local thread when Celery is absent.

    Returns ``"queued"`` (Celery), ``"running"`` (inline thread) or
    ``"pending"`` when neither backend is available.
    """
    from webui.backend import tasks

    if tasks._CELERY_AVAILABLE and tasks.celery_app is not None:
        # Enqueue only when a worker is actually listening. Otherwise the job
        # would sit in "queued" forever; falling through to the inline thread
        # keeps a single-process deployment usable.
        try:
            has_worker = bool(tasks.celery_app.control.ping(timeout=0.2))
        except Exception:
            has_worker = False
        if has_worker:
            tasks.screen_library.delay(
                job_id,
                req.library_path,
                req.checkpoint,
                req.mode,
                req.top_k,
                req.target_config,
            )
            return "queued"
    if os.environ.get("THERMOVS_INLINE_SCREENING", "1") == "1":
        threading.Thread(
            target=tasks.run_screening_job,
            args=(
                job_id,
                req.library_path,
                req.checkpoint,
                req.mode,
                req.top_k,
                req.target_config,
            ),
            daemon=True,
        ).start()
        return "running"
    return "pending"


@router.post("/screen/start")
def start_screening(req: ScreenStart):
    from webui.backend.models.database import ScreeningJob
    from webui.backend.paths import resolve_path

    # Validate the cheap request arguments first: a bad mode or top_k should be
    # reported as such instead of as a missing checkpoint.
    if req.mode not in VALID_MODES:
        raise HTTPException(
            400, f"unknown mode: {req.mode!r} (expected one of {VALID_MODES})"
        )
    if req.top_k < 1:
        raise HTTPException(400, f"top_k must be >= 1, got {req.top_k}")

    library_path = resolve_path(req.library_path)
    if not req.library_path or not os.path.isfile(library_path):
        raise HTTPException(400, f"library not found: {req.library_path!r}")
    checkpoint = resolve_path(req.checkpoint)
    if not os.path.isfile(checkpoint):
        raise HTTPException(
            400,
            f"checkpoint not found: {req.checkpoint!r} "
            "(train one with scripts/train_flow.py or pass a submodel path)",
        )
    target_config = resolve_path(req.target_config or _DEFAULT_TARGET_CONFIG)
    if not os.path.isfile(target_config):
        shown = req.target_config or _DEFAULT_TARGET_CONFIG
        raise HTTPException(400, f"target config not found: {shown!r}")
    req = req.model_copy(
        update={
            "library_path": library_path,
            "checkpoint": checkpoint,
            "target_config": target_config,
        }
    )

    session = _get_session()
    try:
        job = ScreeningJob(
            model_id=req.model_id,
            library_path=req.library_path,
            mode=req.mode,
            status="pending",
            progress=0.0,
        )
        session.add(job)
        session.commit()
        session.refresh(job)
        job_id = job.id
    finally:
        session.close()

    try:
        status = _dispatch(job_id, req)
    except Exception as exc:  # broker down, import error, ...
        session = _get_session()
        try:
            job = session.get(ScreeningJob, job_id)
            if job is not None:
                job.status = "failed"
                job.result_path = tasks_error_path(job_id)
                with open(job.result_path, "w") as f:
                    f.write(f"dispatch failed: {exc}\n")
                session.commit()
        finally:
            session.close()
        raise HTTPException(503, f"could not dispatch screening job: {exc}")

    resp = {"job_id": job_id, "status": status, "mode": req.mode}
    if status == "pending":
        resp["note"] = (
            "no worker backend available; start Celery or set "
            "THERMOVS_INLINE_SCREENING=1"
        )
    return resp


def tasks_error_path(job_id: int) -> str:
    """Path of the error log written for a failed job."""
    from webui.backend.paths import results_path

    d = results_path("webui")
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, f"job_{job_id}.error.txt")


@router.get("/screen/{job_id}")
def get_screening_status(job_id: int):
    from webui.backend.models.database import ScreeningJob

    session = _get_session()
    try:
        job = session.get(ScreeningJob, job_id)
        if job is None:
            raise HTTPException(404, f"job {job_id} not found")
        resp = {
            "job_id": job.id,
            "progress": round(float(job.progress or 0.0), 4),
            "status": job.status,
            "mode": job.mode,
        }
        if job.status == "failed" and job.result_path:
            resp["error_log"] = job.result_path
        return resp
    finally:
        session.close()


@lru_cache(maxsize=4)
def _csv_row_offsets(path: str, mtime_ns: int, size: int) -> tuple[int, ...]:
    """Byte offset of every data row in a CSV (header excluded).

    Cached by ``(path, mtime, size)`` so paging through a multi-million-row
    hit list does not re-scan the whole file on every request.
    """
    offsets = []
    with open(path, "rb") as f:
        f.readline()  # header
        while True:
            pos = f.tell()
            line = f.readline()
            if not line:
                break
            offsets.append(pos)
    return tuple(offsets)


@router.get("/screen/{job_id}/results")
def get_screening_results(job_id: int, page: int = 1, per_page: int = 50):
    import csv

    from webui.backend.models.database import ScreeningJob

    if page < 1:
        raise HTTPException(400, "page must be >= 1")
    if not 1 <= per_page <= 1000:
        raise HTTPException(400, "per_page must be between 1 and 1000")

    session = _get_session()
    try:
        job = session.get(ScreeningJob, job_id)
        if job is None:
            raise HTTPException(404, f"job {job_id} not found")
        status = job.status
        result_path = job.result_path
    finally:
        session.close()

    if status == "failed":
        message = ""
        if result_path and os.path.exists(result_path):
            with open(result_path) as f:
                message = f.read()[-4000:]
        return {
            "job_id": job_id,
            "status": status,
            "hits": [],
            "total": 0,
            "page": page,
            "per_page": per_page,
            "error": message or "screening job failed",
        }
    if status != "completed" or not result_path:
        return {
            "job_id": job_id,
            "status": status,
            "hits": [],
            "total": 0,
            "page": page,
            "per_page": per_page,
        }
    if not os.path.exists(result_path):
        raise HTTPException(404, f"result file missing: {result_path!r}")

    # Use cached row offsets: compute the total once, then seek directly to
    # the requested page instead of parsing every preceding row per request.
    stat = os.stat(result_path)
    offsets = _csv_row_offsets(result_path, stat.st_mtime_ns, stat.st_size)
    total = len(offsets)
    start = (page - 1) * per_page
    stop = start + per_page

    rows = []
    with open(result_path, "rb") as f:
        header_line = f.readline()
        header = next(
            csv.reader([header_line.decode("utf-8-sig").rstrip("\r\n")])
        )
        for off in offsets[start:stop]:
            f.seek(off)
            line = f.readline().decode("utf-8")
            values = next(csv.reader([line]))
            rows.append(dict(zip(header, values)))
    return {
        "job_id": job_id,
        "status": "completed",
        "hits": rows,
        "total": total,
        "page": page,
        "per_page": per_page,
    }
