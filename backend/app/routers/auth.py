"""Comptes et jetons JWT (séance 6) : inscription, connexion, compte connecté."""
from __future__ import annotations

from datetime import datetime, timezone

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.security import OAuth2PasswordRequestForm
from sqlalchemy import select
from sqlalchemy.orm import Session

from ..config import settings
from ..database import get_db
from ..models import User
from ..schemas import Token, UserCreate, UserOut
from ..security import Account, create_access_token, current_user, hash_password, verify_password
from ..services import audit

router = APIRouter(prefix="/api/auth", tags=["authentification"])


@router.post("/register", response_model=UserOut, status_code=status.HTTP_201_CREATED)
def register(body: UserCreate, db: Session = Depends(get_db)) -> User:
    """Crée un compte médecin. Le rôle n'est jamais choisi à l'inscription : un administrateur le
    donne ensuite (écran Administration) ou avec scripts/create_admin.py."""
    if not settings.allow_registration:
        raise HTTPException(status.HTTP_403_FORBIDDEN, "Inscription désactivée : demandez un compte à l'administrateur")
    email = body.email.strip().lower()
    if db.scalar(select(User).where(User.email == email)):
        raise HTTPException(status.HTTP_409_CONFLICT, "Cet e-mail est déjà utilisé")
    user = User(email=email, full_name=body.full_name.strip(), hashed_password=hash_password(body.password),
                role="medecin")
    db.add(user)
    db.flush()
    audit.record(db, email, "compte.inscription", "user", user.id, email)
    db.commit()
    db.refresh(user)
    return user


@router.post("/token", response_model=Token)
def login(form: OAuth2PasswordRequestForm = Depends(), db: Session = Depends(get_db)) -> Token:
    """Connexion (formulaire OAuth2 : username = e-mail). 401 : identifiants incorrects ;
    403 : compte désactivé."""
    email = form.username.strip().lower()
    user = db.scalar(select(User).where(User.email == email))
    if user is None or not verify_password(form.password, user.hashed_password):
        audit.record(db, email, "compte.connexion_refusee", "user", user.id if user else None,
                     "identifiants incorrects")
        db.commit()
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Identifiants incorrects",
                            headers={"WWW-Authenticate": "Bearer"})
    if not user.is_active:
        audit.record(db, email, "compte.connexion_refusee", "user", user.id, "compte désactivé")
        db.commit()
        raise HTTPException(status.HTTP_403_FORBIDDEN, "Compte désactivé : contactez un administrateur")
    user.last_login_at = datetime.now(timezone.utc)
    audit.record(db, email, "compte.connexion", "user", user.id, user.role)
    db.commit()
    return Token(access_token=create_access_token(user))


@router.get("/me", response_model=UserOut)
def me(user: Account = Depends(current_user)) -> Account:
    """Compte connecté (rôle compris) ; le « poste local » si l'authentification est désactivée."""
    return user
