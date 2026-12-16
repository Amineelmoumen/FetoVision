"""Administration (rôle « admin ») : comptes et journal d'audit. 403 pour un médecin."""
from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from ..database import get_db
from ..deps import Page, pagination
from ..models import AuditEvent, User
from ..schemas import AuditOut, UserOut, UserUpdate
from ..security import Account, require_admin
from ..services import audit

router = APIRouter(prefix="/api/admin", tags=["administration"], dependencies=[Depends(require_admin)])


@router.get("/users", response_model=list[UserOut])
def list_users(db: Session = Depends(get_db)) -> list[User]:
    return list(db.scalars(select(User).order_by(User.created_at, User.id)).all())


def _active_admins(db: Session) -> int:
    return db.scalar(select(func.count()).select_from(User).where(User.role == "admin", User.is_active.is_(True)))


@router.patch("/users/{user_id}", response_model=UserOut)
def update_user(user_id: int, body: UserUpdate, admin: Account = Depends(require_admin),
                db: Session = Depends(get_db)) -> User:
    """Rôle, activation, nom. Garde-fous : on ne retire pas ses propres droits et il reste
    toujours au moins un administrateur actif (409 sinon)."""
    user = db.get(User, user_id)
    if user is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Compte introuvable")
    loses_admin = user.role == "admin" and user.is_active and (
        (body.role is not None and body.role != "admin") or body.is_active is False)
    if loses_admin and user.id == admin.id:
        raise HTTPException(status.HTTP_409_CONFLICT,
                            "Vous ne pouvez pas retirer vos propres droits ni désactiver votre compte")
    if loses_admin and _active_admins(db) <= 1:
        raise HTTPException(status.HTTP_409_CONFLICT, "Il doit rester au moins un administrateur actif")
    changes = []
    for field, value in body.model_dump(exclude_unset=True).items():
        if value is not None and getattr(user, field) != value:
            changes.append(f"{field} : {getattr(user, field)} -> {value}")
            setattr(user, field, value)
    if changes:
        audit.record(db, admin.email, "compte.modification", "user", user.id, f"{user.email} · " + "; ".join(changes))
    db.commit()
    db.refresh(user)
    return user


@router.get("/audit", response_model=list[AuditOut])
def audit_log(action: str | None = Query(None, max_length=64, description="Préfixe d'action, ex. mesure."),
              actor: str | None = Query(None, max_length=255), page: Page = Depends(pagination),
              db: Session = Depends(get_db)) -> list[AuditOut]:
    query = select(AuditEvent).order_by(AuditEvent.at.desc(), AuditEvent.id.desc())
    if action:
        query = query.where(AuditEvent.action.startswith(action, autoescape=True))
    if actor:
        query = query.where(AuditEvent.actor == actor)
    rows = db.scalars(query.limit(page.limit).offset(page.offset)).all()
    return [AuditOut.model_validate(r).model_copy(update={"action_label": audit.ACTIONS.get(r.action, r.action)})
            for r in rows]
