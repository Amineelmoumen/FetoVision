"""Schémas d'entrée/sortie de l'API (Pydantic v2) : entrées validées, sorties documentées (/docs)."""
from __future__ import annotations

from datetime import date, datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

MeasureKind = Literal["hc", "bpd", "ofd", "ac", "fl"]
Role = Literal["medecin", "admin"]
MeasureStatus = Literal["a_valider", "validee", "corrigee", "rejetee"]


# --- Patientes ----------------------------------------------------------------------------
class PatientCreate(BaseModel):
    code: str = Field(min_length=1, max_length=64, description="Pseudonyme, ex. P-0001 (jamais le nom)")
    lmp_date: date | None = Field(default=None, description="Date des dernières règles (DDR)")
    birth_year: int | None = Field(default=None, ge=1950, le=2015)
    notes: str = Field(default="", max_length=2000)


class PatientUpdate(PatientCreate):
    """PUT : remplacement complet. Un champ absent reprend sa valeur par défaut (DDR vide...)."""


class GrowthStatus(BaseModel):
    code: str
    label: str
    alert: bool


class ExamWindow(BaseModel):
    """Échographie recommandée (T1, T2, T3) et son état pour cette grossesse."""

    key: str
    label: str
    start_weeks: float
    end_weeks: float
    status: Literal["faite", "en_cours", "a_venir", "manquee", "inconnue"]
    exam_ids: list[int] = Field(default_factory=list)


class PatientOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    code: str
    lmp_date: date | None
    birth_year: int | None
    notes: str
    created_at: datetime
    updated_at: datetime | None = None
    ga_today_weeks: float | None = None
    ga_today_label: str | None = None
    trimester: int | None = Field(default=None, description="Trimestre d'aujourd'hui (1, 2, 3), selon la DDR")
    exam_count: int = 0
    last_exam_date: date | None = None
    last_efw_g: float | None = None
    last_efw_percentile: float | None = None
    growth: GrowthStatus | None = Field(default=None, description="Interprétation du dernier examen")
    pending_reviews: int = Field(default=0, description="Mesures de l'IA en attente de validation")
    next_window: ExamWindow | None = Field(default=None, description="Prochaine échographie recommandée")


# --- Examens et mesures -------------------------------------------------------------------
class MeasurementIn(BaseModel):
    kind: MeasureKind
    value_mm: float = Field(gt=0, lt=1000)
    source: Literal["manuel", "ia"] = "manuel"
    model_version: str | None = Field(default=None, max_length=64)


class MeasurementOut(MeasurementIn):
    model_config = ConfigDict(from_attributes=True)

    id: int
    status: MeasureStatus = "validee"
    ai_value_mm: float | None = None
    reviewed_by: str | None = None
    reviewed_at: datetime | None = None
    created_at: datetime | None = None


class ReviewIn(BaseModel):
    """Décision du médecin sur une mesure : valider, corriger (nouvelle valeur) ou rejeter."""

    action: Literal["valider", "corriger", "rejeter"]
    value_mm: float | None = Field(default=None, gt=0, lt=1000, description="Obligatoire pour corriger")
    note: str = Field(default="", max_length=300)

    @model_validator(mode="after")
    def _value_for_correction(self) -> ReviewIn:
        if self.action == "corriger" and self.value_mm is None:
            raise ValueError("value_mm est obligatoire pour corriger une mesure")
        return self


class ExamCreate(BaseModel):
    exam_date: date
    notes: str = Field(default="", max_length=2000)
    measurements: list[MeasurementIn] = Field(default_factory=list)

    @model_validator(mode="after")
    def _one_measure_per_kind(self) -> ExamCreate:
        kinds = [m.kind for m in self.measurements]
        if len(kinds) != len(set(kinds)):
            raise ValueError("une seule mesure de chaque type par examen")
        return self


class ExamUpdate(BaseModel):
    """PUT : date et notes de l'examen (les mesures ont leurs propres routes)."""

    exam_date: date
    notes: str = Field(default="", max_length=2000)


class ExamOut(BaseModel):
    id: int
    patient_id: int
    exam_date: date
    notes: str
    created_at: datetime | None = None
    updated_at: datetime | None = None
    measurements: list[MeasurementOut]
    pending_reviews: int = 0
    provisional: bool = Field(default=False, description="Synthèse calculée avec des mesures de l'IA à valider")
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
    provisional: bool = False


class GrowthOut(BaseModel):
    patient_id: int
    points: list[GrowthPoint]
    reference: list[dict[str, float]]


class TimelineOut(BaseModel):
    """Frise de la grossesse : trimestres, échographies recommandées, examens réalisés."""

    patient_id: int
    lmp_date: date | None
    ga_today_weeks: float | None
    term_weeks: float = 41.0
    trimesters: list[dict[str, Any]]
    windows: list[ExamWindow]
    exams: list[dict[str, Any]]


# --- File de travail ----------------------------------------------------------------------
class PendingReview(BaseModel):
    patient_id: int
    patient_code: str
    exam_id: int
    exam_date: date
    measurement: MeasurementOut


class GrowthAlert(BaseModel):
    patient_id: int
    patient_code: str
    exam_id: int
    exam_date: date
    efw_g: float | None
    efw_percentile: float | None
    growth: GrowthStatus


class DueExam(BaseModel):
    patient_id: int
    patient_code: str
    ga_today_label: str | None
    window: ExamWindow


class WorklistOut(BaseModel):
    pending: list[PendingReview]
    alerts: list[GrowthAlert]
    due: list[DueExam]


# --- Comptes ------------------------------------------------------------------------------
class UserCreate(BaseModel):
    """Inscription : le rôle n'est pas choisi ici (toujours « medecin »)."""

    email: str = Field(pattern=r"^[^@\s]+@[^@\s]+\.[^@\s]+$", max_length=255)
    password: str = Field(min_length=8, max_length=128)
    full_name: str = Field(default="", max_length=255)


class UserOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    email: str
    full_name: str
    role: str
    is_active: bool = True
    created_at: datetime | None = None
    last_login_at: datetime | None = None


class UserUpdate(BaseModel):
    """PATCH (administrateur) : seuls les champs envoyés changent."""

    role: Role | None = None
    is_active: bool | None = None
    full_name: str | None = Field(default=None, max_length=255)


class Token(BaseModel):
    access_token: str
    token_type: str = "bearer"


class AuditOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    at: datetime
    actor: str
    action: str
    action_label: str = ""
    entity: str
    entity_id: int | None
    detail: str


# --- Automatisation -----------------------------------------------------------------------
class AutomationEventOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    at: datetime
    event: str
    patient_code: str | None
    status: str
    http_status: int | None
    detail: str
    payload: dict[str, Any]


class AutomationStatus(BaseModel):
    enabled: bool = Field(description="Webhook n8n configuré (N8N_WEBHOOK_URL)")
    target: str | None = Field(description="Hôte du webhook (le chemin n'est jamais affiché)")
    secret: bool = Field(description="En-tête secret configuré (N8N_SECRET)")
    counts: dict[str, int]
    last: AutomationEventOut | None


# --- Tableau de bord ----------------------------------------------------------------------
class DayCount(BaseModel):
    day: date
    count: int
    errors: int = 0


class RouteStat(BaseModel):
    method: str
    route: str
    count: int
    errors: int
    p50_ms: float
    p95_ms: float


class Share(BaseModel):
    label: str
    count: int


class ModelScore(BaseModel):
    key: str
    module: str | None
    metric: str
    value: float


class StatsOut(BaseModel):
    days: int
    since: datetime
    totals: dict[str, int]
    latency: dict[str, float | None]
    requests_per_day: list[DayCount]
    routes: list[RouteStat]
    analyses_per_day: list[DayCount]
    planes: list[Share]
    targets: list[Share]
    analysis_ms: dict[str, float | None]
    stages_ms: dict[str, float]
    review: dict[str, Any]
    automation: dict[str, int]
    models: list[ModelScore]
