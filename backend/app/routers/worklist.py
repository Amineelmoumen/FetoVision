"""File de travail du poste : mesures de l'IA à valider, alertes de croissance, échographies à programmer."""
from __future__ import annotations

from datetime import date

from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from fetovision_core.clinical import format_ga

from ..database import get_db
from ..models import PENDING
from ..schemas import DueExam, ExamWindow, GrowthAlert, GrowthStatus, MeasurementOut, PendingReview, WorklistOut
from ..security import current_user
from ..services import clinic, pregnancy

router = APIRouter(prefix="/api/worklist", tags=["poste de travail"], dependencies=[Depends(current_user)])


@router.get("", response_model=WorklistOut)
def worklist(limit: int = Query(20, ge=1, le=200, description="Éléments au plus par liste"),
             db: Session = Depends(get_db)) -> WorklistOut:
    pending, alerts, due = [], [], []
    today = date.today()
    for patient in clinic.patients_with_exams(db):
        for exam in patient.exams:
            pending += [PendingReview(patient_id=patient.id, patient_code=patient.code, exam_id=exam.id,
                                      exam_date=exam.exam_date, measurement=MeasurementOut.model_validate(m))
                        for m in exam.measurements if m.status == PENDING]
        last = clinic.last_assessed(patient)
        if last and last[1]["growth"]["alert"]:
            exam, a = last
            alerts.append(GrowthAlert(patient_id=patient.id, patient_code=patient.code, exam_id=exam.id,
                                      exam_date=exam.exam_date, efw_g=a["efw_g"], efw_percentile=a["efw_percentile"],
                                      growth=GrowthStatus(**a["growth"])))
        ga = clinic.reference_ga(patient, today)
        upcoming = pregnancy.next_window(clinic.exam_windows(patient, ga))
        if pregnancy.is_due(upcoming, ga):
            due.append(DueExam(patient_id=patient.id, patient_code=patient.code,
                               ga_today_label=format_ga(ga), window=ExamWindow(**upcoming)))
    pending.sort(key=lambda p: (p.exam_date, p.exam_id), reverse=True)
    alerts.sort(key=lambda a: a.exam_date, reverse=True)
    due.sort(key=lambda d: (d.window.start_weeks, d.patient_code))
    return WorklistOut(pending=pending[:limit], alerts=alerts[:limit], due=due[:limit])
