"""Shared SQLAlchemy engine/session helpers.

A single engine is created per process for a given ``THERMOVS_DB_URL`` so that
per-request code does not rebuild engines (and re-run ``create_all``) on every
call, which is both slow and prone to leaving file handles open.

The default SQLite file lives in ``<repo>/data/thermovs.db``.  Anchoring it to
the repository (instead of ``os.getcwd()``) means the API, the Celery worker
and the CLI scripts all address the same database no matter which directory
they were launched from — in Docker the API and worker are separate containers
that only share the mounted ``/app/data`` volume, so a CWD-relative path would
silently give each of them a private, empty database.
"""

import os
from functools import lru_cache
from pathlib import Path


def default_db_path() -> Path:
    """Absolute path of the default SQLite database file."""
    from webui.backend.paths import REPO_ROOT

    legacy = REPO_ROOT / "thermovs.db"
    current = REPO_ROOT / "data" / "thermovs.db"
    # Honour a database created by older releases at the repo root so an
    # existing project does not appear to lose its targets and jobs.
    if legacy.exists() and not current.exists():
        return legacy
    return current


def db_url() -> str:
    """Return the configured database URL (``THERMOVS_DB_URL`` wins)."""
    env = os.environ.get("THERMOVS_DB_URL")
    if env:
        return env
    return f"sqlite:///{default_db_path().as_posix()}"


def _sqlite_file(url: str) -> Path | None:
    """Return the on-disk file behind a SQLite URL, if it is a real file."""
    if not url.startswith("sqlite:"):
        return None
    path = url.split("sqlite:", 1)[1]
    if path.startswith("///"):
        path = path[3:]
    elif path.startswith("//"):
        path = path[2:]
    else:
        # ``sqlite://`` without a path (or ``:memory:``) has no file.
        return None
    if not path or path == ":memory:" or path.startswith("file::memory:"):
        return None
    return Path(path)


def _prepare_sqlite_dir(engine) -> None:
    """Enable WAL so the API can read while a worker writes the same file.

    The API and the Celery worker run as separate processes/containers against
    one SQLite file; without WAL + a busy timeout concurrent access raises
    ``database is locked`` instead of waiting briefly.
    """
    from sqlalchemy import event

    @event.listens_for(engine, "connect")
    def _set_pragmas(dbapi_conn, _record):  # pragma: no cover - driver hook
        cursor = dbapi_conn.cursor()
        try:
            cursor.execute("PRAGMA journal_mode=WAL")
            cursor.execute("PRAGMA synchronous=NORMAL")
            cursor.execute("PRAGMA busy_timeout=30000")
        finally:
            cursor.close()


def _ensure_sqlite_columns(engine) -> None:
    """Add columns introduced after a database was first created.

    ``Base.metadata.create_all`` only creates missing tables; it never ALTERs
    an existing one. A database created by an older release is therefore
    missing newer columns (notably ``screening_jobs.status``), and every ORM
    query fails with ``no such column``. Add them in place.
    """
    from sqlalchemy import inspect, text

    wanted = {
        "targets": {
            "name": "VARCHAR",
            "protein_sequence": "TEXT",
            "config_yaml": "TEXT",
            "created_at": "DATETIME",
        },
        "models": {
            "target_id": "INTEGER",
            "architecture": "VARCHAR",
            "checkpoint_path": "VARCHAR",
            "metrics_json": "JSON",
            "status": "VARCHAR",
        },
        "screening_jobs": {
            "model_id": "INTEGER",
            "library_path": "VARCHAR",
            "mode": "VARCHAR",
            "status": "VARCHAR",
            "progress": "FLOAT DEFAULT 0.0",
            "result_path": "VARCHAR",
            "created_at": "DATETIME",
        },
    }
    inspector = inspect(engine)
    tables = set(inspector.get_table_names())
    with engine.begin() as conn:
        for table, columns in wanted.items():
            if table not in tables:
                continue
            existing = {c["name"] for c in inspector.get_columns(table)}
            for name, ddl in columns.items():
                if name not in existing:
                    conn.execute(
                        text(f'ALTER TABLE "{table}" ADD COLUMN "{name}" {ddl}')
                    )


@lru_cache(maxsize=4)
def _engine(url: str):
    from sqlalchemy import create_engine
    from webui.backend.models.database import Base

    kwargs = {}
    if url.startswith("sqlite"):
        kwargs["connect_args"] = {"check_same_thread": False}
        path = _sqlite_file(url)
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
    engine = create_engine(url, **kwargs)
    if url.startswith("sqlite"):
        _prepare_sqlite_dir(engine)
    Base.metadata.create_all(engine)
    if url.startswith("sqlite"):
        _ensure_sqlite_columns(engine)
    return engine


def get_engine(url: str | None = None):
    """Return the (cached) engine for ``url`` or the configured database."""
    return _engine(url or db_url())


@lru_cache(maxsize=4)
def _sessionmaker(url: str):
    from sqlalchemy.orm import sessionmaker

    return sessionmaker(bind=_engine(url))


def get_session(url: str | None = None):
    """Open a new session against the configured database."""
    url = url or db_url()
    return _sessionmaker(url)()


def reset_engine_cache() -> None:
    """Drop cached engines/session factories (used by tests)."""
    for fn in (_engine, _sessionmaker):
        fn.cache_clear()
