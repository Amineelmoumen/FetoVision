"""Tables : comptes, patientes pseudonymisées, examens, mesures, journal d'audit et journaux de suivi.

Données de santé : on ne stocke qu'un code pseudonyme par patiente (pas de nom,
pas de CIN). Loi 09-08 / CNDP : déclaration nécessaire avant toute donnée réelle.
Les valeurs dérivées (EPF, percentile, AG) sont recalculées à la volée.

Une base créée par une version antérieure reçoit les nouvelles colonnes au démarrage de
l'API (database.ensure_schema) : create_all() ne modifie jamais une table existante.
"""
from __future__ import annotations

from datetime import date, datetime, timezone

from sqlalchemy import JSON, Boolean, Date, DateTime, Float, ForeignKey, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from .database import Base

ROLES = ("medecin", "admin")
# Cycle de vie d'une mesure. Une mesure proposée par l'IA reste « à valider » jusqu'à la décision
# du médecin : validée telle quelle, corrigée (la valeur de l'IA est conservée) ou rejetée (elle ne
# compte plus dans l'EPF ni dans la courbe). Une mesure saisie par le médecin est validée d'emblée.
PENDING, VALIDATED, CORRECTED, REJECTED = "a_valider", "validee", "corrigee", "rejetee"
STATUSES = (PENDING, VALIDATED, CORRECTED, REJECTED)


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class User(Base):
    __tablename__ = "users"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    email: Mapped[str] = mapped_column(String(255), unique=True, index=True)
    full_name: Mapped[str] = mapped_column(String(255), default="")
    hashed_password: Mapped[str] = mapped_column(String(255))
    role: Mapped[str] = mapped_column(String(32), default="medecin")  # medecin | admin
    is_active: Mapped[bool] = mapped_column(Boolean, default=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    last_login_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class Patient(Base):
    __tablename__ = "patients"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    code: Mapped[str] = mapped_column(String(64), unique=True, index=True)  # pseudonyme, ex. P-0001
    lmp_date: Mapped[date | None] = mapped_column(Date, nullable=True)      # date des dernières règles
    birth_year: Mapped[int | None] = mapped_column(Integer, nullable=True)
    notes: Mapped[str] = mapped_column(Text, default="")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    updated_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True, onupdate=utcnow)

    exams: Mapped[list[Exam]] = relationship(back_populates="patient", cascade="all, delete-orphan",
                                             order_by="Exam.exam_date")


class Exam(Base):
    __tablename__ = "exams"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    patient_id: Mapped[int] = mapped_column(ForeignKey("patients.id", ondelete="CASCADE"), index=True)
    exam_date: Mapped[date] = mapped_column(Date)
    notes: Mapped[str] = mapped_column(Text, default="")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    updated_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True, onupdate=utcnow)

    patient: Mapped[Patient] = relationship(back_populates="exams")
    measurements: Mapped[list[Measurement]] = relationship(back_populates="exam", cascade="all, delete-orphan",
                                                           order_by="Measurement.id")


class Measurement(Base):
    __tablename__ = "measurements"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    exam_id: Mapped[int] = mapped_column(ForeignKey("exams.id", ondelete="CASCADE"), index=True)
    kind: Mapped[str] = mapped_column(String(8))           # hc, bpd, ofd, ac, fl
    value_mm: Mapped[float] = mapped_column(Float)
    source: Mapped[str] = mapped_column(String(16), default="manuel")  # manuel | ia
    model_version: Mapped[str | None] = mapped_column(String(64), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    status: Mapped[str] = mapped_column(String(16), default=VALIDATED)
    ai_value_mm: Mapped[float | None] = mapped_column(Float, nullable=True)  # valeur de l'IA avant correction
    reviewed_by: Mapped[str | None] = mapped_column(String(255), nullable=True)
    reviewed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    exam: Mapped[Exam] = relationship(back_populates="measurements")


class AuditEvent(Base):
    """Traçabilité : qui a fait quoi, quand (création, modification, validation, suppression...)."""

    __tablename__ = "audit_events"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, index=True)
    actor: Mapped[str] = mapped_column(String(255))
    action: Mapped[str] = mapped_column(String(64), index=True)
    entity: Mapped[str] = mapped_column(String(32))
    entity_id: Mapped[int | None] = mapped_column(Integer, nullable=True)
    detail: Mapped[str] = mapped_column(Text, default="")


class RequestLog(Base):
    """Une requête de l'API : route, code de réponse, durée (tableau de bord)."""

    __tablename__ = "request_logs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, index=True)
    method: Mapped[str] = mapped_column(String(8))
    route: Mapped[str] = mapped_column(String(255))
    status_code: Mapped[int] = mapped_column(Integer)
    duration_ms: Mapped[float] = mapped_column(Float)


class AnalysisLog(Base):
    """Une analyse d'échographie : plan reconnu, confiance, cible mesurée, temps par étape."""

    __tablename__ = "analysis_logs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, index=True)
    actor: Mapped[str] = mapped_column(String(255))
    requested_target: Mapped[str] = mapped_column(String(16))
    target: Mapped[str | None] = mapped_column(String(16), nullable=True)
    plane: Mapped[str | None] = mapped_column(String(64), nullable=True)
    plane_confidence: Mapped[float | None] = mapped_column(Float, nullable=True)
    models: Mapped[str] = mapped_column(String(255), default="")
    measured: Mapped[bool] = mapped_column(Boolean, default=False)
    unit: Mapped[str | None] = mapped_column(String(8), nullable=True)
    warnings: Mapped[int] = mapped_column(Integer, default=0)
    duration_ms: Mapped[float] = mapped_column(Float)
    timings: Mapped[dict] = mapped_column(JSON, default=dict)


class AutomationEvent(Base):
    """Événement envoyé (ou non) au webhook n8n : alerte de croissance, nouvel examen, test."""

    __tablename__ = "automation_events"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, index=True)
    event: Mapped[str] = mapped_column(String(64))
    patient_code: Mapped[str | None] = mapped_column(String(64), nullable=True)
    status: Mapped[str] = mapped_column(String(16))  # en_attente | envoye | echec | desactive
    http_status: Mapped[int | None] = mapped_column(Integer, nullable=True)
    detail: Mapped[str] = mapped_column(Text, default="")
    payload: Mapped[dict] = mapped_column(JSON, default=dict)
