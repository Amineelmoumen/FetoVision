"""Calculs cliniques partagés par les routes : terme, synthèse d'examen, état du dossier.

Les routes restent minces (lecture des paramètres, codes HTTP) ; la logique est ici et dans
fetovision_core.clinical, testée à part.
"""
from __future__ import annotations

from datetime import date

from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload

from fetovision_core.clinical import assess_exam, format_ga, ga_from_lmp

from ..models import PENDING, REJECTED, Exam, Measurement, Patient
from ..schemas import ExamOut, ExamWindow, GrowthStatus, MeasurementOut, PatientOut
from . import pregnancy

WITH_EXAMS = selectinload(Patient.exams).selectinload(Exam.measurements)  # évite une requête par patiente


def patients_with_exams(db: Session) -> list[Patient]:
    """Toutes les patientes, examens et mesures chargés en trois requêtes (file de travail, statistiques)."""
    return list(db.scalars(select(Patient).options(WITH_EXAMS)).all())


def reference_ga(patient: Patient, on: date) -> float | None:
    """Terme en SA d'après la DDR (None sans DDR ou hors de 0-44 SA)."""
    if patient.lmp_date is None:
        return None
    ga = ga_from_lmp(patient.lmp_date, on)
    return ga if 0 <= ga <= 44 else None


def counted(exam: Exam) -> list[Measurement]:
    """Mesures prises en compte : toutes, sauf celles rejetées par le médecin."""
    return [m for m in exam.measurements if m.status != REJECTED]


def measures(exam: Exam) -> dict[str, float]:
    return {m.kind: m.value_mm for m in counted(exam)}


def is_provisional(exam: Exam) -> bool:
    return any(m.status == PENDING for m in exam.measurements)


def assess(exam: Exam, patient: Patient) -> dict:
    return assess_exam(measures(exam), reference_ga(patient, exam.exam_date))


def exam_ga(exam: Exam, patient: Patient, assessment: dict | None = None) -> float | None:
    """Terme de l'examen : d'après la DDR, sinon d'après la biométrie."""
    ga = reference_ga(patient, exam.exam_date)
    if ga is None:
        ga = (assessment or assess(exam, patient))["ga_biometry_weeks"]
    return ga


def exam_out(exam: Exam, patient: Patient) -> ExamOut:
    return ExamOut(id=exam.id, patient_id=exam.patient_id, exam_date=exam.exam_date, notes=exam.notes,
                   created_at=exam.created_at, updated_at=exam.updated_at,
                   measurements=[MeasurementOut.model_validate(m) for m in exam.measurements],
                   pending_reviews=sum(m.status == PENDING for m in exam.measurements),
                   provisional=is_provisional(exam), assessment=assess(exam, patient))


def last_assessed(patient: Patient) -> tuple[Exam, dict] | None:
    """Dernier examen dont le poids fœtal a un percentile (celui qui dit où en est la croissance)."""
    for exam in reversed(patient.exams):
        a = assess(exam, patient)
        if a["efw_percentile"] is not None:
            return exam, a
    return None


def exam_windows(patient: Patient, ga_today: float | None) -> list[dict]:
    return pregnancy.windows(ga_today, [(e.id, reference_ga(patient, e.exam_date)) for e in patient.exams])


def patient_out(patient: Patient, today: date | None = None) -> PatientOut:
    ga = reference_ga(patient, today or date.today())
    exams = patient.exams
    last = last_assessed(patient)
    upcoming = pregnancy.next_window(exam_windows(patient, ga))
    return PatientOut.model_validate(patient).model_copy(update={
        "ga_today_weeks": ga,
        "ga_today_label": format_ga(ga) if ga is not None else None,
        "trimester": pregnancy.trimester(ga),
        "exam_count": len(exams),
        "last_exam_date": exams[-1].exam_date if exams else None,
        "last_efw_g": last[1]["efw_g"] if last else None,
        "last_efw_percentile": last[1]["efw_percentile"] if last else None,
        "growth": GrowthStatus(**last[1]["growth"]) if last else None,
        "pending_reviews": sum(m.status == PENDING for e in exams for m in e.measurements),
        "next_window": ExamWindow(**upcoming) if upcoming else None,
    })
