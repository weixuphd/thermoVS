"""SQLAlchemy ORM models for targets, models, and screening jobs.

Declared with the SQLAlchemy 2.0 ``Mapped`` / ``mapped_column`` style so that
attribute types are real Python types (``int``, ``str``, ...) for type checkers
instead of the legacy ``Column[...]`` descriptors.
"""

from datetime import datetime, timezone
from typing import Any, Optional

from sqlalchemy import DateTime, Float, Integer, JSON, String, Text
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


def _utcnow() -> datetime:
    """Timezone-aware UTC timestamp (``datetime.utcnow`` is deprecated)."""
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    pass


class Target(Base):
    __tablename__ = "targets"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    name: Mapped[str] = mapped_column(String, unique=True, index=True)
    protein_sequence: Mapped[Optional[str]] = mapped_column(Text)
    config_yaml: Mapped[Optional[str]] = mapped_column(Text)
    created_at: Mapped[Optional[datetime]] = mapped_column(DateTime, default=_utcnow)


class Model(Base):
    __tablename__ = "models"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    target_id: Mapped[Optional[int]] = mapped_column(Integer)
    architecture: Mapped[Optional[str]] = mapped_column(String)
    checkpoint_path: Mapped[Optional[str]] = mapped_column(String)
    metrics_json: Mapped[Optional[Any]] = mapped_column(JSON)
    status: Mapped[Optional[str]] = mapped_column(String, default="training")


class ScreeningJob(Base):
    __tablename__ = "screening_jobs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    model_id: Mapped[Optional[int]] = mapped_column(Integer)
    library_path: Mapped[Optional[str]] = mapped_column(String)
    mode: Mapped[Optional[str]] = mapped_column(String)
    status: Mapped[Optional[str]] = mapped_column(String, default="pending")
    progress: Mapped[Optional[float]] = mapped_column(Float, default=0.0)
    result_path: Mapped[Optional[str]] = mapped_column(String)
    created_at: Mapped[Optional[datetime]] = mapped_column(DateTime, default=_utcnow)
