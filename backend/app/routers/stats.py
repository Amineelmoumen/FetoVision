"""Tableau de bord (séance 1 : observabilité ; évaluation du projet) : usage, performances, qualité de l'IA.

GET /api/stats?days=N agrège les journaux sur les N derniers jours (UTC) :
- API : requêtes par jour, erreurs, temps de réponse p50/p95 par route ;
- IA : analyses par jour, plans reconnus, durée par étape, décisions des médecins sur les
  mesures proposées (taux d'acceptation, écart moyen des corrections) ;
- automatisations : événements envoyés à n8n ; modèles : métriques de validation.

Lecture par un compte connecté, ou par le rapport hebdomadaire de n8n avec le secret partagé
(en-tête X-FetoVision-Secret) : ces chiffres sont agrégés, sans donnée de patiente.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from datetime import date, datetime, time, timedelta, timezone

from fastapi import APIRouter, Depends, Query
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from ..database import get_db
from ..models import (CORRECTED, PENDING, REJECTED, VALIDATED, AnalysisLog, AutomationEvent, Exam, Measurement,
                      RequestLog)
from ..schemas import DayCount, ModelScore, RouteStat, Share, StatsOut
from ..security import reader_or_automation
from ..services import clinic, registry
from ..services.monitoring import percentile

router = APIRouter(prefix="/api/stats", tags=["suivi"], dependencies=[Depends(reader_or_automation)])
STAGES = ("decode", "planes", "segmentation", "render")
TOP_ROUTES = 8


def _day(at: datetime) -> date:
    return (at.astimezone(timezone.utc) if at.tzinfo else at).date()


def _round(value: float | None, digits: int = 1) -> float | None:
    return None if value is None else round(value, digits)


def _requests(db: Session, since: datetime, days: list[date]) -> dict:
    rows = db.execute(select(RequestLog.at, RequestLog.method, RequestLog.route, RequestLog.status_code,
                             RequestLog.duration_ms).where(RequestLog.at >= since)).all()
    per_day = {d: [0, 0] for d in days}
    routes: dict[tuple[str, str], list[tuple[int, float]]] = defaultdict(list)
    for at, method, route, code, ms in rows:
        bucket = per_day.get(_day(at))
        if bucket is not None:
            bucket[0] += 1
            bucket[1] += code >= 500
        routes[(method, route)].append((code, ms))
    durations = [row.duration_ms for row in rows]
    codes = [row.status_code for row in rows]
    server_errors = sum(code >= 500 for code in codes)
    top = sorted(routes.items(), key=lambda item: len(item[1]), reverse=True)[:TOP_ROUTES]
    return {
        "count": len(rows), "client_errors": sum(400 <= code < 500 for code in codes),
        "server_errors": server_errors,
        "latency": {"p50_ms": _round(percentile(durations, 50)), "p95_ms": _round(percentile(durations, 95)),
                    "error_rate": round(server_errors / len(rows), 4) if rows else None},
        "per_day": [DayCount(day=d, count=c, errors=e) for d, (c, e) in per_day.items()],
        "routes": [RouteStat(method=method, route=route, count=len(calls), errors=sum(c >= 500 for c, _ in calls),
                             p50_ms=_round(percentile([ms for _, ms in calls], 50)) or 0.0,
                             p95_ms=_round(percentile([ms for _, ms in calls], 95)) or 0.0)
                   for (method, route), calls in top],
    }


def _analyses(db: Session, since: datetime, days: list[date]) -> dict:
    rows = db.scalars(select(AnalysisLog).where(AnalysisLog.at >= since)).all()
    per_day = Counter(_day(r.at) for r in rows)
    stages = {stage: [r.timings.get(stage) for r in rows if (r.timings or {}).get(stage) is not None]
              for stage in STAGES}
    confidences = [r.plane_confidence for r in rows if r.plane_confidence is not None]
    return {
        "count": len(rows),
        "per_day": [DayCount(day=d, count=per_day.get(d, 0)) for d in days],
        "planes": [Share(label=label or "Sans classifieur", count=n)
                   for label, n in Counter(r.plane for r in rows).most_common()],
        "targets": [Share(label=label or "aucune", count=n)
                    for label, n in Counter(r.target for r in rows).most_common()],
        "duration": {"p50_ms": _round(percentile([r.duration_ms for r in rows], 50)),
                     "p95_ms": _round(percentile([r.duration_ms for r in rows], 95)),
                     "mean_confidence": _round(sum(confidences) / len(confidences), 4) if confidences else None},
        "stages": {stage: round(sum(v) / len(v), 1) for stage, v in stages.items() if v},
    }


def _review(db: Session, since: datetime) -> dict:
    rows = db.scalars(select(Measurement).where(Measurement.source == "ia", Measurement.created_at >= since)).all()
    by_status = Counter(m.status for m in rows)
    decided = by_status[VALIDATED] + by_status[CORRECTED] + by_status[REJECTED]
    corrected = [m for m in rows if m.status == CORRECTED and m.ai_value_mm is not None]
    by_kind: dict[str, list[float]] = defaultdict(list)
    for m in corrected:
        by_kind[m.kind].append(abs(m.ai_value_mm - m.value_mm))
    return {
        "proposed": len(rows), "pending": by_status[PENDING], "validated": by_status[VALIDATED],
        "corrected": by_status[CORRECTED], "rejected": by_status[REJECTED],
        "acceptance_rate": round(by_status[VALIDATED] / decided, 4) if decided else None,
        "correction_mae_mm": round(sum(sum(v) for v in by_kind.values()) / len(corrected), 2) if corrected else None,
        "correction_mae_by_kind": {kind: round(sum(v) / len(v), 2) for kind, v in sorted(by_kind.items())},
    }


def _models() -> list[ModelScore]:
    scores = []
    for key, meta in registry.describe().items():
        for metric, value in sorted((meta.get("metrics") or {}).items()):
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                scores.append(ModelScore(key=key, module=meta.get("module"), metric=metric, value=float(value)))
    return scores


@router.get("", response_model=StatsOut)
def stats(days: int = Query(7, ge=1, le=365, description="Période : les N derniers jours"),
          db: Session = Depends(get_db)) -> StatsOut:
    today = datetime.now(timezone.utc).date()
    day_list = [today - timedelta(days=days - 1 - i) for i in range(days)]
    since = datetime.combine(day_list[0], time.min, tzinfo=timezone.utc)
    requests = _requests(db, since, day_list)
    analyses = _analyses(db, since, day_list)
    patients = clinic.patients_with_exams(db)
    alerts = sum(1 for p in patients if (last := clinic.last_assessed(p)) and last[1]["growth"]["alert"])
    automation = dict(db.execute(select(AutomationEvent.status, func.count()).where(AutomationEvent.at >= since)
                                 .group_by(AutomationEvent.status)).all())
    return StatsOut(
        days=days, since=since,
        totals={"patients": len(patients), "exams": sum(len(p.exams) for p in patients),
                "exams_period": db.scalar(select(func.count()).select_from(Exam).where(Exam.created_at >= since)),
                "measurements": db.scalar(select(func.count()).select_from(Measurement)),
                "requests": requests["count"], "client_errors": requests["client_errors"],
                "server_errors": requests["server_errors"], "analyses": analyses["count"], "growth_alerts": alerts},
        latency=requests["latency"], requests_per_day=requests["per_day"], routes=requests["routes"],
        analyses_per_day=analyses["per_day"], planes=analyses["planes"], targets=analyses["targets"],
        analysis_ms=analyses["duration"], stages_ms=analyses["stages"], review=_review(db, since),
        automation=automation, models=_models(),
    )
