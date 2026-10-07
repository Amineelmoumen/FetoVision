"""Schémas d'entrée/sortie de l'API (Pydantic v2)."""
from __future__ import annotations

from datetime import date, datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

MeasureKind = Literal["hc", "bpd", "ofd", "ac", "fl"]


class PatientCreate(BaseModel):
    code: str = Field(min_length=1, max_length=64, description="Pseudonyme, ex. P-0001 (jamais le nom)")
    lmp_date: date | None = Field(default=None, description="Date des dernières règles (DDR)")
    birth_year: int | None = Field(default=None, ge=1950, le=2015)
    notes: str = ""


class PatientOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    code: str
    lmp_date: date | None
    birth_year: int | None
    notes: str
    created_at: datetime
    ga_today_weeks: float | None = None
    ga_today_label: str | None = None
    exam_count: int = 0


class MeasurementIn(BaseModel):
    kind: MeasureKind
    value_mm: float = Field(gt=0, lt=1000)
    source: Literal["manuel", "ia"] = "manuel"
    model_version: str | None = None


class MeasurementOut(MeasurementIn):
    model_config = ConfigDict(from_attributes=True)

    id: int


class ExamCreate(BaseModel):
    exam_date: date
    notes: str = ""
    measurements: list[MeasurementIn] = Field(default_factory=list)


class ExamOut(BaseModel):
    id: int
    patient_id: int
    exam_date: date
    notes: str
    measurements: list[MeasurementOut]
    assessment: dict[str, Any]


class GrowthPoint(BaseModel):
    exam_id: int
    exam_date: date
    ga_weeks: float | None
    efw_g: float | None
    efw_percentile: float | None
    hc_mm: float | None = None
    bpd_mm: float | None = None
    ac_mm: float | None = None
    fl_mm: float | None = None


class GrowthOut(BaseModel):
    patient_id: int
    points: list[GrowthPoint]
    reference: list[dict[str, float]]


class UserCreate(BaseModel):
    email: str = Field(pattern=r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
    password: str = Field(min_length=8)
    full_name: str = ""


class UserOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    email: str
    full_name: str
    role: str


class Token(BaseModel):
    access_token: str
    token_type: str = "bearer"
