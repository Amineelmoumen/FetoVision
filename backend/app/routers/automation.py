"""Automatisation n8n (TP4) : état du webhook, événements envoyés, test d'envoi (administrateurs)."""
from __future__ import annotations

from fastapi import APIRouter, Depends, Query
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from ..config import settings
from ..database import get_db
from ..models import AutomationEvent
from ..schemas import AutomationEventOut, AutomationStatus
from ..security import Account, current_user, require_admin
from ..services import audit, automation

router = APIRouter(prefix="/api/automation", tags=["automatisation"])


@router.get("/status", response_model=AutomationStatus, dependencies=[Depends(current_user)])
def automation_status(db: Session = Depends(get_db)) -> AutomationStatus:
    counts = dict(db.execute(select(AutomationEvent.status, func.count()).group_by(AutomationEvent.status)).all())
    last = db.scalar(select(AutomationEvent).order_by(AutomationEvent.id.desc()).limit(1))
    return AutomationStatus(enabled=bool(settings.n8n_webhook_url), target=automation.webhook_host(),
                            secret=bool(settings.n8n_secret), counts=counts,
                            last=AutomationEventOut.model_validate(last) if last else None)


@router.get("/events", response_model=list[AutomationEventOut], dependencies=[Depends(require_admin)])
def automation_events(limit: int = Query(50, ge=1, le=500), event: str | None = Query(None, max_length=64),
                      db: Session = Depends(get_db)) -> list[AutomationEvent]:
    query = select(AutomationEvent).order_by(AutomationEvent.id.desc()).limit(limit)
    if event:
        query = query.where(AutomationEvent.event == event)
    return list(db.scalars(query).all())


@router.post("/test", response_model=AutomationEventOut)
def send_test(user: Account = Depends(require_admin), db: Session = Depends(get_db)) -> AutomationEvent:
    """Envoie tout de suite un événement « test » au webhook et renvoie le résultat (envoyé, échec...)."""
    row = automation.queue(db, "test", {"message": "Événement de test envoyé depuis l'écran Automatisations",
                                        "requested_by": user.email})
    audit.record(db, user.email, "automatisation.test", "automation", None,
                 automation.webhook_host() or "non configuré")
    db.commit()
    automation.deliver(row.id)
    db.refresh(row)
    return row
