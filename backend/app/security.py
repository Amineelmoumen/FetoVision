"""Authentification JWT et rôles (séance 6 du cours).

- Mots de passe hachés avec Argon2 (pwdlib), jamais stockés en clair.
- Jeton JWT signé HS256 : sub (identifiant du compte), role, iat, exp.
- 401 : jeton absent, invalide ou expiré, compte désactivé : il faut se (re)connecter.
  403 : connecté, mais le rôle ne permet pas l'action (réservée aux administrateurs).
- Le rôle du jeton sert à l'interface ; l'API relit le compte en base à chaque requête :
  un rôle retiré ou un compte désactivé s'applique tout de suite, sans attendre l'expiration.

Authentification désactivée (AUTH_ENABLED=false, poste de développement) : toutes les
requêtes viennent du « poste local », administrateur, sans connexion.
"""
from __future__ import annotations

import hmac
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

import jwt
from fastapi import Depends, HTTPException, Request, status
from fastapi.security import OAuth2PasswordBearer
from pwdlib import PasswordHash
from sqlalchemy.orm import Session

from .config import settings
from .database import get_db
from .models import User

password_hash = PasswordHash.recommended()  # Argon2
oauth2_scheme = OAuth2PasswordBearer(tokenUrl="/api/auth/token", auto_error=False)
ALGORITHM = "HS256"
ADMIN_ONLY = "Action réservée aux administrateurs"


@dataclass(frozen=True)
class LocalUser:
    """Utilisateur implicite quand l'authentification est désactivée."""

    id: int = 0
    email: str = "poste-local"
    full_name: str = "Poste local"
    role: str = "admin"
    is_active: bool = True
    created_at: datetime | None = None
    last_login_at: datetime | None = None


LOCAL_USER = LocalUser()
AUTOMATION_USER = LocalUser(id=-1, email="n8n", full_name="Automatisation n8n", role="automatisation")
Account = User | LocalUser


def hash_password(password: str) -> str:
    return password_hash.hash(password)


def verify_password(password: str, hashed: str) -> bool:
    return password_hash.verify(password, hashed)


def create_access_token(user: User) -> str:
    now = datetime.now(timezone.utc)
    claims = {"sub": str(user.id), "email": user.email, "role": user.role, "iat": now,
              "exp": now + timedelta(minutes=settings.jwt_expire_minutes)}
    return jwt.encode(claims, settings.jwt_secret, algorithm=ALGORITHM)


def decode_access_token(token: str) -> dict:
    return jwt.decode(token, settings.jwt_secret, algorithms=[ALGORITHM], options={"require": ["sub", "exp"]})


def _unauthorized(detail: str = "Authentification requise") -> HTTPException:
    return HTTPException(status.HTTP_401_UNAUTHORIZED, detail=detail, headers={"WWW-Authenticate": "Bearer"})


def current_user(token: str | None = Depends(oauth2_scheme), db: Session = Depends(get_db)) -> Account:
    """Compte connecté (401 sinon) ; le poste local si l'authentification est désactivée."""
    if not settings.auth_enabled:
        return LOCAL_USER
    if not token:
        raise _unauthorized()
    try:
        payload = decode_access_token(token)
    except jwt.PyJWTError:
        raise _unauthorized("Jeton invalide ou expiré : reconnectez-vous") from None
    subject = str(payload.get("sub", ""))
    user = db.get(User, int(subject)) if subject.isdigit() else None
    if user is None:
        raise _unauthorized("Compte introuvable : reconnectez-vous")
    if not user.is_active:
        raise _unauthorized("Compte désactivé : contactez un administrateur")
    return user


def require_role(*roles: str) -> Callable[..., Account]:
    """Dépendance FastAPI : 403 si le rôle du compte connecté n'est pas dans `roles`."""
    def dependency(user: Account = Depends(current_user)) -> Account:
        if user.role not in roles:
            raise HTTPException(status.HTTP_403_FORBIDDEN, ADMIN_ONLY if roles == ("admin",) else "Rôle insuffisant")
        return user
    return dependency


require_admin = require_role("admin")


def reader_or_automation(request: Request, token: str | None = Depends(oauth2_scheme),
                         db: Session = Depends(get_db)) -> Account:
    """Compte connecté, ou le workflow n8n qui présente le secret partagé (X-FetoVision-Secret).

    Réservé aux statistiques agrégées (aucune donnée de patiente) : le rapport hebdomadaire
    de n8n les lit sans compte ni jeton qui expire.
    """
    secret = request.headers.get("X-FetoVision-Secret", "")
    if settings.n8n_secret and secret and hmac.compare_digest(secret.encode(), settings.n8n_secret.encode()):
        return AUTOMATION_USER
    return current_user(token, db)
