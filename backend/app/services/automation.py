"""Événements envoyés au workflow n8n (TP4) : nouvel examen, alerte de croissance, test.

L'API poste un JSON sur le webhook N8N_WEBHOOK_URL ; le workflow importé depuis
automation/n8n/ envoie l'e-mail d'alerte et ajoute une ligne dans Google Sheets.

- Chaque événement est d'abord enregistré (table automation_events), puis envoyé en tâche de
  fond après la réponse : un n8n lent ou arrêté ne ralentit ni ne bloque jamais le médecin.
- Sans URL configurée, l'événement est seulement journalisé (statut « desactive »).
- Aucune donnée identifiante : le code pseudonyme de la patiente, jamais de nom.
"""
from __future__ import annotations

from datetime import datetime, timezone
from urllib.parse import urlsplit

import httpx
from sqlalchemy.orm import Session

from ..config import settings
from ..database import SessionLocal
from ..models import AutomationEvent, Patient
from ..schemas import ExamOut

PENDING, SENT, FAILED, DISABLED = "en_attente", "envoye", "echec", "desactive"
EVENTS = {"examen.cree": "Nouvel examen", "alerte.croissance": "Alerte de croissance", "test": "Test"}
NOT_CONFIGURED = "N8N_WEBHOOK_URL non configurée : événement journalisé, non envoyé"
DISCLAIMER = "Aide à la décision : l'interprétation doit être validée par un médecin."
transport: httpx.BaseTransport | None = None  # remplacé dans les tests (httpx.MockTransport)


def webhook_host(url: str | None = None) -> str | None:
    """Hôte du webhook pour l'affichage (le chemin, qui peut contenir un secret, n'est jamais montré)."""
    parts = urlsplit(url if url is not None else settings.n8n_webhook_url)
    return parts.netloc or None


def exam_payload(patient: Patient, exam: ExamOut) -> dict:
    a = exam.assessment
    return {
        "patient": {"id": patient.id, "code": patient.code},
        "exam": {
            "id": exam.id,
            "date": exam.exam_date.isoformat(),
            "ga_label": a.get("ga_reference_label") if a.get("ga_reference_weeks") is not None
            else a.get("ga_biometry_label"),
            "efw_g": round(a["efw_g"]) if a.get("efw_g") is not None else None,
            "efw_percentile": round(a["efw_percentile"], 1) if a.get("efw_percentile") is not None else None,
            "growth": a.get("growth"),
            "provisional": exam.provisional,
            "measurements_mm": {m.kind: m.value_mm for m in exam.measurements if m.status != "rejetee"},
        },
        "link": f"{settings.ui_url.rstrip('/')}/dossier?id={patient.id}",
    }


def queue(db: Session, event: str, data: dict, patient_code: str | None = None) -> AutomationEvent:
    """Enregistre l'événement (envoyé après le commit, par `deliver`)."""
    enabled = bool(settings.n8n_webhook_url)
    row = AutomationEvent(event=event, patient_code=patient_code, payload=data, status=PENDING if enabled else DISABLED,
                          detail="" if enabled else NOT_CONFIGURED)
    db.add(row)
    return row


def exam_events(db: Session, patient: Patient, exam: ExamOut, *, alert_only: bool = False) -> list[AutomationEvent]:
    """Événements d'un examen : « examen.cree » et, si le poids sort de p10-p90, « alerte.croissance »."""
    data = exam_payload(patient, exam)
    rows = [] if alert_only else [queue(db, "examen.cree", data, patient.code)]
    if (exam.assessment.get("growth") or {}).get("alert"):
        rows.append(queue(db, "alerte.croissance", data, patient.code))
    return rows


def body(row: AutomationEvent) -> dict:
    created = row.at or datetime.now(timezone.utc)
    return {"event": row.event, "event_label": EVENTS.get(row.event, row.event), "event_id": row.id,
            "created_at": created.isoformat(), "source": "FetoVision", "disclaimer": DISCLAIMER, **(row.payload or {})}


def deliver(event_id: int) -> None:
    """Envoie un événement en attente au webhook et enregistre le résultat (tâche de fond)."""
    with SessionLocal() as db:
        row = db.get(AutomationEvent, event_id)
        if row is None or row.status != PENDING:
            return
        if not settings.n8n_webhook_url:
            row.status, row.detail = DISABLED, NOT_CONFIGURED
            db.commit()
            return
        headers = {"X-FetoVision-Event": row.event}
        if settings.n8n_secret:
            headers["X-FetoVision-Secret"] = settings.n8n_secret
        try:
            with httpx.Client(timeout=settings.n8n_timeout_s, transport=transport) as client:
                res = client.post(settings.n8n_webhook_url, json=body(row), headers=headers)
        except httpx.HTTPError as exc:
            row.status, row.http_status = FAILED, None
            row.detail = f"n8n injoignable ({exc.__class__.__name__})"
        else:
            row.http_status = res.status_code
            row.status = SENT if res.is_success else FAILED
            row.detail = "" if res.is_success else f"Réponse {res.status_code} de n8n : {res.text[:200]}"
        db.commit()
