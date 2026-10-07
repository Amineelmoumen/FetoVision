"""Patientes, examens, courbe de croissance et compte rendu PDF."""
from __future__ import annotations

from datetime import date

from fastapi import APIRouter, Depends, HTTPException, Response, status
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from fetovision_core.clinical import assess_exam, efw_reference_curve, format_ga, ga_from_lmp

from ..database import get_db
from ..models import Exam, Measurement, Patient
from ..schemas import (ExamCreate, ExamOut, GrowthOut, GrowthPoint, MeasurementOut, PatientCreate,
                       PatientOut)
from ..security import current_user
from ..services.reports import exam_report_pdf

router = APIRouter(prefix="/api/patients", tags=["patientes"], dependencies=[Depends(current_user)])


def _get_patient(db: Session, patient_id: int) -> Patient:
    patient = db.get(Patient, patient_id)
    if patient is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Patiente introuvable")
    return patient


def _get_exam(db: Session, patient_id: int, exam_id: int) -> Exam:
    exam = db.get(Exam, exam_id)
    if exam is None or exam.patient_id != patient_id:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Examen introuvable")
    return exam


def _reference_ga(patient: Patient, on: date) -> float | None:
    if patient.lmp_date is None:
        return None
    ga = ga_from_lmp(patient.lmp_date, on)
    return ga if 0 <= ga <= 44 else None


def _patient_out(patient: Patient) -> PatientOut:
    ga = _reference_ga(patient, date.today())
    return PatientOut.model_validate(patient).model_copy(update={
        "ga_today_weeks": ga, "ga_today_label": format_ga(ga) if ga is not None else None,
        "exam_count": len(patient.exams)})


def _measures(exam: Exam) -> dict[str, float]:
    return {m.kind: m.value_mm for m in exam.measurements}


def _exam_out(exam: Exam, patient: Patient) -> ExamOut:
    return ExamOut(id=exam.id, patient_id=exam.patient_id, exam_date=exam.exam_date, notes=exam.notes,
                   measurements=[MeasurementOut.model_validate(m) for m in exam.measurements],
                   assessment=assess_exam(_measures(exam), _reference_ga(patient, exam.exam_date)))


@router.get("", response_model=list[PatientOut])
def list_patients(db: Session = Depends(get_db)) -> list[PatientOut]:
    patients = db.scalars(select(Patient).order_by(Patient.created_at.desc())).all()
    return [_patient_out(p) for p in patients]


@router.post("", response_model=PatientOut, status_code=status.HTTP_201_CREATED)
def create_patient(body: PatientCreate, db: Session = Depends(get_db)) -> PatientOut:
    patient = Patient(**body.model_dump())
    db.add(patient)
    try:
        db.commit()
    except IntegrityError:
        db.rollback()
        raise HTTPException(status.HTTP_409_CONFLICT, f"Le code {body.code} existe déjà") from None
    db.refresh(patient)
    return _patient_out(patient)


@router.get("/{patient_id}", response_model=PatientOut)
def get_patient(patient_id: int, db: Session = Depends(get_db)) -> PatientOut:
    return _patient_out(_get_patient(db, patient_id))


@router.delete("/{patient_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_patient(patient_id: int, db: Session = Depends(get_db)) -> Response:
    db.delete(_get_patient(db, patient_id))
    db.commit()
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.get("/{patient_id}/exams", response_model=list[ExamOut])
def list_exams(patient_id: int, db: Session = Depends(get_db)) -> list[ExamOut]:
    patient = _get_patient(db, patient_id)
    return [_exam_out(e, patient) for e in patient.exams]


@router.post("/{patient_id}/exams", response_model=ExamOut, status_code=status.HTTP_201_CREATED)
def create_exam(patient_id: int, body: ExamCreate, db: Session = Depends(get_db)) -> ExamOut:
    patient = _get_patient(db, patient_id)
    exam = Exam(patient_id=patient.id, exam_date=body.exam_date, notes=body.notes,
                measurements=[Measurement(**m.model_dump()) for m in body.measurements])
    db.add(exam)
    db.commit()
    db.refresh(exam)
    db.refresh(patient)
    return _exam_out(exam, patient)


@router.delete("/{patient_id}/exams/{exam_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_exam(patient_id: int, exam_id: int, db: Session = Depends(get_db)) -> Response:
    db.delete(_get_exam(db, patient_id, exam_id))
    db.commit()
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.get("/{patient_id}/growth", response_model=GrowthOut)
def growth(patient_id: int, db: Session = Depends(get_db)) -> GrowthOut:
    patient = _get_patient(db, patient_id)
    points = []
    for exam in patient.exams:
        m = _measures(exam)
        a = assess_exam(m, _reference_ga(patient, exam.exam_date))
        points.append(GrowthPoint(exam_id=exam.id, exam_date=exam.exam_date,
                                  ga_weeks=a["ga_reference_weeks"] or a["ga_biometry_weeks"],
                                  efw_g=a["efw_g"], efw_percentile=a["efw_percentile"],
                                  hc_mm=m.get("hc"), bpd_mm=m.get("bpd"), ac_mm=m.get("ac"), fl_mm=m.get("fl")))
    return GrowthOut(patient_id=patient.id, points=points, reference=efw_reference_curve(14, 42))


@router.get("/{patient_id}/exams/{exam_id}/report.pdf")
def exam_report(patient_id: int, exam_id: int, db: Session = Depends(get_db)) -> Response:
    patient = _get_patient(db, patient_id)
    exam = _get_exam(db, patient_id, exam_id)
    assessment = assess_exam(_measures(exam), _reference_ga(patient, exam.exam_date))
    pdf = exam_report_pdf(patient, exam, assessment)
    filename = f"fetovision_{patient.code}_examen_{exam.id}.pdf".replace(" ", "_")
    return Response(pdf, media_type="application/pdf",
                    headers={"Content-Disposition": f'inline; filename="{filename}"'})
