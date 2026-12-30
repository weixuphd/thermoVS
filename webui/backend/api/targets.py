"""Target management endpoints (DB-backed)."""

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

router = APIRouter()


class TargetCreate(BaseModel):
    name: str
    protein_sequence: str = ""


def _get_session():
    """Open a session on the shared engine (see models.db_session)."""
    from webui.backend.models.db_session import get_session

    return get_session()


@router.get("/targets")
async def list_targets():
    from webui.backend.models.database import Target

    session = _get_session()
    try:
        rows = session.query(Target).all()
        return {
            "targets": [
                {"id": t.id, "name": t.name, "status": "registered"} for t in rows
            ]
        }
    finally:
        session.close()


@router.post("/targets")
async def create_target(req: TargetCreate):
    from webui.backend.models.database import Target

    # Whitespace-only names would create unaddressable rows, so normalise first.
    name = req.name.strip()
    if not name:
        raise HTTPException(400, "target name is required")
    session = _get_session()
    try:
        if session.query(Target).filter_by(name=name).first():
            raise HTTPException(409, f"target exists: {name!r}")
        t = Target(name=name, protein_sequence=req.protein_sequence)
        session.add(t)
        session.commit()
        session.refresh(t)
        return {"id": t.id, "name": t.name, "status": "created"}
    finally:
        session.close()
