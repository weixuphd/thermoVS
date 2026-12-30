"""End-to-end tests for the WebUI target/screening endpoints.

These cover the DB-backed API surface that the React client talks to:
target registration, screening-job validation, job status and paginated
results.  Every test points the backend at a throwaway SQLite file and a
throwaway results directory so the developer's real ``thermovs.db`` and
``results/`` are never touched.
"""

import os

import pytest

pytest.importorskip("fastapi")

from fastapi.testclient import TestClient  # noqa: E402


@pytest.fixture()
def client(tmp_path, monkeypatch):
    """TestClient bound to a temporary database and results directory."""
    db_path = tmp_path / "test.db"
    monkeypatch.setenv("THERMOVS_DB_URL", f"sqlite:///{db_path}")
    monkeypatch.setenv("THERMOVS_RESULTS_DIR", str(tmp_path / "results"))
    # Never dispatch real screening work from a unit test.
    monkeypatch.setenv("THERMOVS_INLINE_SCREENING", "0")

    from webui.backend.models import db_session

    db_session.reset_engine_cache()
    from webui.backend.app import create_app

    with TestClient(create_app()) as c:
        yield c
    db_session.reset_engine_cache()


def _write_completed_job(library_path, result_csv, total_rows=7):
    """Insert a completed job row plus the CSV its results endpoint reads."""
    os.makedirs(os.path.dirname(result_csv), exist_ok=True)
    with open(result_csv, "w") as f:
        f.write("rank,smiles,dG_pred\n")
        for i in range(total_rows):
            f.write(f"{i + 1},C{'C' * (i + 1)},{-1.0 - i * 0.1:.2f}\n")

    from webui.backend.models.database import ScreeningJob
    from webui.backend.models.db_session import get_session

    session = get_session()
    try:
        job = ScreeningJob(
            model_id=0,
            library_path=library_path,
            mode="fast",
            status="completed",
            progress=1.0,
            result_path=result_csv,
        )
        session.add(job)
        session.commit()
        session.refresh(job)
        return job.id
    finally:
        session.close()


def test_targets_create_list_and_reject_duplicate(client):
    r = client.post("/api/v1/targets", json={"name": "EGFR", "protein_sequence": "MK"})
    assert r.status_code == 200, r.text
    created = r.json()
    assert created["name"] == "EGFR"
    assert created["status"] == "created"

    listing = client.get("/api/v1/targets")
    assert listing.status_code == 200
    names = [t["name"] for t in listing.json()["targets"]]
    assert "EGFR" in names

    dup = client.post("/api/v1/targets", json={"name": "EGFR", "protein_sequence": ""})
    assert dup.status_code == 409

    blank = client.post("/api/v1/targets", json={"name": "  ", "protein_sequence": ""})
    assert blank.status_code == 400, "whitespace-only names must be rejected"


def test_screen_start_rejects_missing_library(client):
    r = client.post(
        "/api/v1/screen/start",
        json={"model_id": 0, "library_path": "/nonexistent/lib.smi", "mode": "fast"},
    )
    assert r.status_code == 400
    assert "library" in r.json()["detail"].lower()


def test_screen_start_rejects_bad_mode_and_top_k(client, tmp_path):
    lib = tmp_path / "lib.smi"
    lib.write_text("CCO ethanol\n")

    bad_mode = client.post(
        "/api/v1/screen/start",
        json={"model_id": 0, "library_path": str(lib), "mode": "turbo"},
    )
    assert bad_mode.status_code == 400
    assert "mode" in bad_mode.json()["detail"].lower()

    bad_k = client.post(
        "/api/v1/screen/start",
        json={
            "model_id": 0,
            "library_path": str(lib),
            "mode": "fast",
            "top_k": 0,
        },
    )
    assert bad_k.status_code == 400
    assert "top_k" in bad_k.json()["detail"].lower()


def test_screen_start_reports_pending_without_worker(client, tmp_path, monkeypatch):
    # Celery may be installed in the test environment; force the no-worker
    # branch so this test is independent of whether a broker happens to exist.
    from webui.backend import tasks

    monkeypatch.setattr(tasks, "_CELERY_AVAILABLE", False)
    monkeypatch.setattr(tasks, "celery_app", None)

    lib = tmp_path / "lib.smi"
    lib.write_text("CCO ethanol\n")
    ckpt = tmp_path / "ckpt.pt"
    ckpt.write_bytes(b"not a real checkpoint")
    cfg = tmp_path / "target.yaml"
    cfg.write_text("name: test\n")

    r = client.post(
        "/api/v1/screen/start",
        json={
            "model_id": 0,
            "library_path": str(lib),
            "checkpoint": str(ckpt),
            "target_config": str(cfg),
            "mode": "fast",
        },
    )
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["job_id"] >= 1
    assert body["status"] == "pending"
    assert "THERMOVS_INLINE_SCREENING" in body.get("note", "")

    status = client.get(f"/api/v1/screen/{body['job_id']}")
    assert status.status_code == 200
    assert status.json()["status"] == "pending"


def test_screen_status_unknown_job_is_404(client):
    assert client.get("/api/v1/screen/9999").status_code == 404
    assert client.get("/api/v1/screen/9999/results").status_code == 404


def test_screen_results_paginate(client, tmp_path):
    lib = tmp_path / "lib.smi"
    lib.write_text("CCO ethanol\n")
    result_csv = str(tmp_path / "results" / "job_1.csv")
    job_id = _write_completed_job(str(lib), result_csv, total_rows=7)

    first = client.get(f"/api/v1/screen/{job_id}/results?page=1&per_page=3")
    assert first.status_code == 200, first.text
    body = first.json()
    assert body["total"] == 7
    assert body["status"] == "completed"
    assert len(body["hits"]) == 3
    assert body["hits"][0]["rank"] == "1"

    second = client.get(f"/api/v1/screen/{job_id}/results?page=2&per_page=3")
    assert [h["rank"] for h in second.json()["hits"]] == ["4", "5", "6"]

    last = client.get(f"/api/v1/screen/{job_id}/results?page=3&per_page=3")
    assert [h["rank"] for h in last.json()["hits"]] == ["7"]

    beyond = client.get(f"/api/v1/screen/{job_id}/results?page=9&per_page=3")
    assert beyond.status_code == 200
    assert beyond.json()["total"] == 7
    assert beyond.json()["hits"] == []


def test_screen_results_validates_paging(client):
    assert client.get("/api/v1/screen/1/results?page=0").status_code == 400
    assert client.get("/api/v1/screen/1/results?per_page=0").status_code == 400
    assert client.get("/api/v1/screen/1/results?per_page=5000").status_code == 400


def test_legacy_database_gets_new_columns(tmp_path, monkeypatch):
    """A DB created by an older release must be ALTERed, not crash."""
    import sqlite3

    db = tmp_path / "legacy.db"
    con = sqlite3.connect(db)
    con.execute(
        "CREATE TABLE screening_jobs "
        "(id INTEGER PRIMARY KEY, library_path VARCHAR, mode VARCHAR)"
    )
    con.commit()
    con.close()

    monkeypatch.setenv("THERMOVS_DB_URL", f"sqlite:///{db}")
    from sqlalchemy import inspect

    from webui.backend.models import db_session

    db_session.reset_engine_cache()
    try:
        engine = db_session.get_engine()
        cols = {
            c["name"] for c in inspect(engine).get_columns("screening_jobs")
        }
        assert {"status", "progress", "result_path", "created_at"} <= cols

        from webui.backend.models.database import ScreeningJob

        session = db_session.get_session()
        try:
            job = ScreeningJob(library_path="lib.smi", mode="fast", status="pending")
            session.add(job)
            session.commit()
            assert job.id is not None
        finally:
            session.close()
    finally:
        db_session.reset_engine_cache()


def test_screen_results_surfaces_failure_message(client, tmp_path):
    from webui.backend.models.database import ScreeningJob
    from webui.backend.models.db_session import get_session

    err = tmp_path / "results" / "job_err.txt"
    os.makedirs(err.parent, exist_ok=True)
    err.write_text("boom: checkpoint mismatch\n")

    session = get_session()
    try:
        job = ScreeningJob(
            status="failed", progress=0.0, result_path=str(err), mode="fast"
        )
        session.add(job)
        session.commit()
        session.refresh(job)
        job_id = job.id
    finally:
        session.close()

    r = client.get(f"/api/v1/screen/{job_id}/results")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "failed"
    assert "boom" in body["error"]
    assert body["hits"] == []
