"""Pydantic schemas for API request/response validation."""
from pydantic import BaseModel
from typing import Optional, List
from datetime import datetime


class TargetCreate(BaseModel):
    name: str
    protein_sequence: str


class TargetResponse(BaseModel):
    id: int
    name: str
    status: str
    created_at: Optional[datetime] = None


class ModelResponse(BaseModel):
    id: int
    target_id: int
    architecture: str
    status: str


class ScreeningJobCreate(BaseModel):
    model_id: int
    library_path: str
    mode: str = "accurate"


class ScreeningJobResponse(BaseModel):
    job_id: int
    progress: float
    status: str
    eta: Optional[str] = None
