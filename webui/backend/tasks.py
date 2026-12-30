"""Celery app and background tasks for ThermoVS WebUI.

Referenced by docker-compose as ``webui.backend.tasks.celery_app``.
Broker/backend default to local Redis; without Redis the API still runs and
screening jobs are executed inline in a worker thread (see
``api/screening.py``), or left pending when ``THERMOVS_INLINE_SCREENING=0``.
"""

import os
import subprocess
import sys

REDIS_URL = os.environ.get("REDIS_URL", "redis://localhost:6379/0")

try:
    from celery import Celery

    celery_app = Celery("thermovs", broker=REDIS_URL, backend=REDIS_URL)
    celery_app.conf.update(
        task_track_started=True,
        result_expires=86400,
    )
    _CELERY_AVAILABLE = True
except Exception:  # celery not installed
    celery_app = None  # type: ignore
    _CELERY_AVAILABLE = False


def _get_session():
    """Open a session on the shared engine (see models.db_session)."""
    from webui.backend.models.db_session import get_session

    return get_session()


def _error_path(job_id: int) -> str:
    from webui.backend.api.screening import tasks_error_path

    return tasks_error_path(job_id)


def _finish(job_id: int, status: str, progress: float, result_path: str | None) -> None:
    from webui.backend.models.database import ScreeningJob

    session = _get_session()
    try:
        job = session.get(ScreeningJob, job_id)
        if job is None:
            return
        job.status = status
        job.progress = progress
        job.result_path = result_path
        session.commit()
    finally:
        session.close()


def run_screening_job(
    job_id: int,
    library_path: str,
    checkpoint: str,
    mode: str = "accurate",
    top_k: int = 500,
    target_config: str | None = None,
) -> dict:
    """Run two-stage screening for a job row, updating progress in the DB.

    Shared by the Celery task and the inline (no-broker) fallback so both
    paths behave identically. ``target_config`` defaults to the repository
    template so older queued messages still run.
    """
    from webui.backend.paths import repo_path, resolve_path, results_path

    if not target_config:
        target_config = repo_path("configs", "targets", "template.yaml")

    _finish(job_id, "running", 0.05, None)

    # Subprocesses are launched from an arbitrary CWD, so every repo asset is
    # passed as an absolute, repository-anchored path.
    out_path = results_path("webui", f"job_{job_id}.csv")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    cmd = [
        sys.executable,
        repo_path("scripts", "run_screening.py"),
        "--library",
        resolve_path(library_path),
        "--checkpoint",
        resolve_path(checkpoint),
        "--target-config",
        resolve_path(target_config),
        "--mode",
        mode,
        "--top-k",
        str(top_k),
        "--output",
        out_path,
        "--device",
        os.environ.get("THERMOVS_SCREEN_DEVICE", "cpu"),
    ]

    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=86400)
    except subprocess.TimeoutExpired:
        err = _error_path(job_id)
        with open(err, "w") as f:
            f.write("screening timed out after 86400s\n")
        _finish(job_id, "failed", 0.0, err)
        return {"status": "failed", "error": "timeout"}

    if proc.returncode != 0:
        err = _error_path(job_id)
        with open(err, "w") as f:
            f.write((proc.stderr or "no stderr")[-8000:])
        _finish(job_id, "failed", 0.0, err)
        return {"status": "failed", "error": (proc.stderr or "")[-2000:]}

    if not os.path.exists(out_path):
        err = _error_path(job_id)
        with open(err, "w") as f:
            f.write(f"screening finished but produced no output at {out_path}\n")
        _finish(job_id, "failed", 0.0, err)
        return {"status": "failed", "error": "missing output"}

    _finish(job_id, "completed", 1.0, out_path)
    return {"status": "completed", "result_path": out_path}


if _CELERY_AVAILABLE:

    @celery_app.task(name="thermovs.screen_library", bind=True)
    def screen_library(
        self,
        job_id: int,
        library_path: str,
        checkpoint: str,
        mode: str = "accurate",
        top_k: int = 500,
        target_config: str | None = None,
    ):
        """Celery wrapper around :func:`run_screening_job`."""
        return run_screening_job(
            job_id, library_path, checkpoint, mode, top_k, target_config
        )
