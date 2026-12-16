"""Patientes, examens et mesures (CRUD), validation des mesures de l'IA, courbe, frise, compte rendu.

Droits : toute personne connectée consulte, crée et modifie ; les suppressions sont réservées
aux administrateurs (403 sinon). Chaque écriture laisse une trace dans le journal d'audit.
"""
from __future__ import annotations

from datetime import date, datetime, timezone

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Query, Response, status
from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from fetovision_core.clinical import efw_reference_curve

from ..database import get_db
from ..deps import Page, pagination
from ..models import CORRECTED, PENDING, REJECTED, VALIDATED, Exam, Measurement, Patient
from ..schemas import (ExamCreate, ExamOut, ExamUpdate, ExamWindow, GrowthOut, GrowthPoint, MeasurementIn,
                       PatientCreate, PatientOut, PatientUpdate, ReviewIn, TimelineOut)
from ..security import Account, current_user, require_admin
from ..services import audit, automation, clinic, pregnancy
from ..services.reports import exam_report_pdf

router = APIRouter(prefix="/api/patients", tags=["patientes"], dependencies=[Depends(current_user)])
REVIEW_ACTIONS = {"valider": "mesure.validation", "corriger": "mesure.correction", "rejeter": "mesure.rejet"}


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


def _get_measurement(exam: Exam, measurement_id: int) -> Measurement:
    for m in exam.measurements:
        if m.id == measurement_id:
            return m
    raise HTTPException(status.HTTP_404_NOT_FOUND, "Mesure introuvable")


def _new_measurement(m: MeasurementIn) -> Measurement:
    """Une mesure de l'IA arrive « à valider » ; une mesure saisie par le médecin est validée."""
    ai = m.source == "ia"
    return Measurement(kind=m.kind, value_mm=m.value_mm, source=m.source, model_version=m.model_version,
                       status=PENDING if ai else VALIDATED, ai_value_mm=m.value_mm if ai else None)


def _commit_or_conflict(db: Session, code: str) -> None:
    try:
        db.commit()
    except IntegrityError:
        db.rollback()
        raise HTTPException(status.HTTP_409_CONFLICT, f"Le code {code} existe déjà") from None


def _fmt(value: float) -> str:
    return f"{value:.1f}".replace(".", ",")


# --- Patientes ----------------------------------------------------------------------------
@router.get("", response_model=list[PatientOut])
def list_patients(response: Response, q: str | None = Query(None, max_length=64, description="Recherche dans le code"),
                  page: Page = Depends(pagination), db: Session = Depends(get_db)) -> list[PatientOut]:
    """Patientes, des plus récentes aux plus anciennes. Nombre total dans l'en-tête X-Total-Count."""
    query = select(Patient)
    if q and q.strip():
        query = query.where(Patient.code.ilike(f"%{q.strip()}%"))
    response.headers["X-Total-Count"] = str(db.scalar(select(func.count()).select_from(query.subquery())))
    patients = db.scalars(query.options(clinic.WITH_EXAMS).order_by(Patient.created_at.desc(), Patient.id.desc())
                          .limit(page.limit).offset(page.offset)).all()
    return [clinic.patient_out(p) for p in patients]


@router.post("", response_model=PatientOut, status_code=status.HTTP_201_CREATED)
def create_patient(body: PatientCreate, user: Account = Depends(current_user),
                   db: Session = Depends(get_db)) -> PatientOut:
    patient = Patient(**body.model_dump())
    db.add(patient)
    try:
        db.flush()
    except IntegrityError:
        db.rollback()
        raise HTTPException(status.HTTP_409_CONFLICT, f"Le code {body.code} existe déjà") from None
    audit.record(db, user.email, "patiente.creation", "patient", patient.id, patient.code)
    _commit_or_conflict(db, body.code)
    db.refresh(patient)
    return clinic.patient_out(patient)


@router.get("/{patient_id}", response_model=PatientOut)
def get_patient(patient_id: int, db: Session = Depends(get_db)) -> PatientOut:
    return clinic.patient_out(_get_patient(db, patient_id))


@router.put("/{patient_id}", response_model=PatientOut)
def update_patient(patient_id: int, body: PatientUpdate, user: Account = Depends(current_user),
                   db: Session = Depends(get_db)) -> PatientOut:
    """Remplacement complet du dossier (code, DDR, année de naissance, notes) : 409 si le code est pris."""
    patient = _get_patient(db, patient_id)
    changes = []
    for field, value in body.model_dump().items():
        if getattr(patient, field) != value:
            changes.append("notes modifiées" if field == "notes" else f"{field} : {getattr(patient, field)} -> {value}")
            setattr(patient, field, value)
    if changes:
        audit.record(db, user.email, "patiente.modification", "patient", patient.id, "; ".join(changes))
    _commit_or_conflict(db, body.code)
    db.refresh(patient)
    return clinic.patient_out(patient)


@router.delete("/{patient_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_patient(patient_id: int, user: Account = Depends(require_admin), db: Session = Depends(get_db)) -> Response:
    patient = _get_patient(db, patient_id)
    audit.record(db, user.email, "patiente.suppression", "patient", patient.id,
                 f"{patient.code} et {len(patient.exams)} examen(s)")
    db.delete(patient)
    db.commit()
    return Response(status_code=status.HTTP_204_NO_CONTENT)


# --- Examens ------------------------------------------------------------------------------
@router.get("/{patient_id}/exams", response_model=list[ExamOut])
def list_exams(patient_id: int, db: Session = Depends(get_db)) -> list[ExamOut]:
    patient = _get_patient(db, patient_id)
    return [clinic.exam_out(e, patient) for e in patient.exams]


@router.post("/{patient_id}/exams", response_model=ExamOut, status_code=status.HTTP_201_CREATED)
def create_exam(patient_id: int, body: ExamCreate, background: BackgroundTasks,
                user: Account = Depends(current_user), db: Session = Depends(get_db)) -> ExamOut:
    """Les mesures de l'IA (source « ia ») sont enregistrées « à valider ». Un poids hors de p10-p90
    déclenche l'événement n8n « alerte.croissance »."""
    patient = _get_patient(db, patient_id)
    exam = Exam(exam_date=body.exam_date, notes=body.notes,
                measurements=[_new_measurement(m) for m in body.measurements])
    patient.exams.append(exam)
    db.flush()
    out = clinic.exam_out(exam, patient)
    sources = sorted({m.source for m in body.measurements})
    audit.record(db, user.email, "examen.creation", "exam", exam.id,
                 f"{patient.code} · {len(body.measurements)} mesure(s) {'/'.join(sources)}".strip())
    events = automation.exam_events(db, patient, out)
    db.commit()
    for event in events:
        background.add_task(automation.deliver, event.id)
    return out


@router.put("/{patient_id}/exams/{exam_id}", response_model=ExamOut)
def update_exam(patient_id: int, exam_id: int, body: ExamUpdate, user: Account = Depends(current_user),
                db: Session = Depends(get_db)) -> ExamOut:
    """Date et notes de l'examen (les mesures se corrigent une par une)."""
    patient = _get_patient(db, patient_id)
    exam = _get_exam(db, patient_id, exam_id)
    changes = []
    if exam.exam_date != body.exam_date:
        changes.append(f"date : {exam.exam_date:%d/%m/%Y} -> {body.exam_date:%d/%m/%Y}")
    if exam.notes != body.notes:
        changes.append("notes modifiées")
    exam.exam_date, exam.notes = body.exam_date, body.notes
    if changes:
        audit.record(db, user.email, "examen.modification", "exam", exam.id, f"{patient.code} · " + "; ".join(changes))
    db.commit()
    db.refresh(patient)
    return clinic.exam_out(exam, patient)


@router.delete("/{patient_id}/exams/{exam_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_exam(patient_id: int, exam_id: int, user: Account = Depends(require_admin),
                db: Session = Depends(get_db)) -> Response:
    patient = _get_patient(db, patient_id)
    exam = _get_exam(db, patient_id, exam_id)
    audit.record(db, user.email, "examen.suppression", "exam", exam.id,
                 f"{patient.code} · examen du {exam.exam_date:%d/%m/%Y}")
    db.delete(exam)
    db.commit()
    return Response(status_code=status.HTTP_204_NO_CONTENT)


# --- Mesures : ajout, validation, correction, rejet ------------------------------------------
@router.post("/{patient_id}/exams/{exam_id}/measurements", response_model=ExamOut,
             status_code=status.HTTP_201_CREATED)
def add_measurement(patient_id: int, exam_id: int, body: MeasurementIn, user: Account = Depends(current_user),
                    db: Session = Depends(get_db)) -> ExamOut:
    """Ajoute une mesure à un examen ; 409 si une mesure de ce type existe déjà (la corriger)."""
    patient = _get_patient(db, patient_id)
    exam = _get_exam(db, patient_id, exam_id)
    if any(m.kind == body.kind and m.status != REJECTED for m in exam.measurements):
        raise HTTPException(status.HTTP_409_CONFLICT, "Cette mesure existe déjà dans l'examen : corrigez-la")
    measurement = _new_measurement(body)
    exam.measurements.append(measurement)
    db.flush()
    audit.record(db, user.email, "mesure.ajout", "measurement", measurement.id,
                 f"{patient.code} · {body.kind} {_fmt(body.value_mm)} mm ({body.source})")
    db.commit()
    return clinic.exam_out(exam, patient)


def _review(db: Session, user: Account, patient: Patient, measurement: Measurement, body: ReviewIn) -> str:
    """Applique la décision du médecin ; renvoie le détail pour le journal d'audit."""
    before = f"{measurement.kind} {_fmt(measurement.value_mm)} mm"
    if body.action == "valider":
        measurement.status = VALIDATED
        detail = before
    elif body.action == "corriger":
        if measurement.source == "ia" and measurement.ai_value_mm is None:
            measurement.ai_value_mm = measurement.value_mm  # mesure enregistrée avant la validation
        measurement.value_mm = round(body.value_mm, 1)
        measurement.status = CORRECTED if measurement.source == "ia" else VALIDATED
        detail = f"{before} -> {_fmt(measurement.value_mm)} mm"
    else:
        measurement.status = REJECTED
        detail = before
    measurement.reviewed_by, measurement.reviewed_at = user.email, datetime.now(timezone.utc)
    if body.note:
        detail += f" · {body.note}"
    audit.record(db, user.email, REVIEW_ACTIONS[body.action], "measurement", measurement.id,
                 f"{patient.code} · {detail}")
    return detail


def _alert_if_changed(db: Session, background: BackgroundTasks, patient: Patient, exam: Exam,
                      before: dict) -> ExamOut:
    """Après une décision : nouvelle alerte de croissance (absente ou différente avant) -> n8n."""
    out = clinic.exam_out(exam, patient)
    growth = out.assessment["growth"]
    events = []
    if growth["alert"] and growth["code"] != before["growth"]["code"]:
        events = automation.exam_events(db, patient, out, alert_only=True)
    db.commit()
    for event in events:
        background.add_task(automation.deliver, event.id)
    return out


@router.patch("/{patient_id}/exams/{exam_id}/measurements/{measurement_id}", response_model=ExamOut)
def review_measurement(patient_id: int, exam_id: int, measurement_id: int, body: ReviewIn,
                       background: BackgroundTasks, user: Account = Depends(current_user),
                       db: Session = Depends(get_db)) -> ExamOut:
    """Décision du médecin : valider, corriger (value_mm) ou rejeter. Une mesure rejetée ne compte
    plus dans l'EPF ni dans la courbe ; la valeur proposée par l'IA reste conservée (ai_value_mm)."""
    patient = _get_patient(db, patient_id)
    exam = _get_exam(db, patient_id, exam_id)
    measurement = _get_measurement(exam, measurement_id)
    before = clinic.assess(exam, patient)
    reactivated = measurement.status == REJECTED and body.action != "rejeter"
    if reactivated and any(m.kind == measurement.kind and m.status != REJECTED for m in exam.measurements):
        raise HTTPException(status.HTTP_409_CONFLICT, "Une autre mesure de ce type est déjà prise en compte")
    _review(db, user, patient, measurement, body)
    return _alert_if_changed(db, background, patient, exam, before)


@router.post("/{patient_id}/exams/{exam_id}/validate", response_model=ExamOut)
def validate_exam(patient_id: int, exam_id: int, background: BackgroundTasks, user: Account = Depends(current_user),
                  db: Session = Depends(get_db)) -> ExamOut:
    """Valide d'un coup toutes les mesures de l'IA encore « à valider » de l'examen."""
    patient = _get_patient(db, patient_id)
    exam = _get_exam(db, patient_id, exam_id)
    before = clinic.assess(exam, patient)
    for measurement in [m for m in exam.measurements if m.status == PENDING]:
        _review(db, user, patient, measurement, ReviewIn(action="valider"))
    return _alert_if_changed(db, background, patient, exam, before)


@router.delete("/{patient_id}/exams/{exam_id}/measurements/{measurement_id}", response_model=ExamOut)
def delete_measurement(patient_id: int, exam_id: int, measurement_id: int, user: Account = Depends(require_admin),
                       db: Session = Depends(get_db)) -> ExamOut:
    patient = _get_patient(db, patient_id)
    exam = _get_exam(db, patient_id, exam_id)
    measurement = _get_measurement(exam, measurement_id)
    audit.record(db, user.email, "mesure.suppression", "measurement", measurement.id,
                 f"{patient.code} · {measurement.kind} {_fmt(measurement.value_mm)} mm")
    exam.measurements.remove(measurement)
    db.commit()
    return clinic.exam_out(exam, patient)


# --- Suivi : courbe, frise, compte rendu -------------------------------------------------------
@router.get("/{patient_id}/growth", response_model=GrowthOut)
def growth(patient_id: int, db: Session = Depends(get_db)) -> GrowthOut:
    patient = _get_patient(db, patient_id)
    points = []
    for exam in patient.exams:
        m = clinic.measures(exam)
        a = clinic.assess(exam, patient)
        points.append(GrowthPoint(exam_id=exam.id, exam_date=exam.exam_date,
                                  ga_weeks=a["ga_reference_weeks"] or a["ga_biometry_weeks"],
                                  efw_g=a["efw_g"], efw_percentile=a["efw_percentile"],
                                  hc_mm=m.get("hc"), bpd_mm=m.get("bpd"), ac_mm=m.get("ac"), fl_mm=m.get("fl"),
                                  provisional=clinic.is_provisional(exam)))
    return GrowthOut(patient_id=patient.id, points=points, reference=efw_reference_curve(14, 42))


@router.get("/{patient_id}/timeline", response_model=TimelineOut)
def timeline(patient_id: int, db: Session = Depends(get_db)) -> TimelineOut:
    """Trimestres, échographies recommandées (faite, en cours, à venir, manquée) et examens réalisés."""
    patient = _get_patient(db, patient_id)
    ga_today = clinic.reference_ga(patient, date.today())
    exams = []
    for exam in patient.exams:
        a = clinic.assess(exam, patient)
        exams.append({"id": exam.id, "exam_date": exam.exam_date, "ga_weeks": clinic.exam_ga(exam, patient, a),
                      "efw_percentile": a["efw_percentile"], "alert": a["growth"]["alert"],
                      "provisional": clinic.is_provisional(exam)})
    return TimelineOut(patient_id=patient.id, lmp_date=patient.lmp_date, ga_today_weeks=ga_today,
                       term_weeks=pregnancy.TERM_WEEKS, trimesters=pregnancy.TRIMESTERS,
                       windows=[ExamWindow(**w) for w in clinic.exam_windows(patient, ga_today)], exams=exams)


@router.get("/{patient_id}/exams/{exam_id}/report.pdf")
def exam_report(patient_id: int, exam_id: int, db: Session = Depends(get_db)) -> Response:
    patient = _get_patient(db, patient_id)
    exam = _get_exam(db, patient_id, exam_id)
    pdf = exam_report_pdf(patient, exam, clinic.assess(exam, patient))
    filename = f"fetovision_{patient.code}_examen_{exam.id}.pdf".replace(" ", "_")
    return Response(pdf, media_type="application/pdf",
                    headers={"Content-Disposition": f'inline; filename="{filename}"'})
