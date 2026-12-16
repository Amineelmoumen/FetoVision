"""Crée un compte administrateur FetoVision, ou donne le rôle admin à un compte existant.

    python scripts/create_admin.py --email admin@cabinet.ma --name "Dr Admin"
    python scripts/create_admin.py --email dr@cabinet.ma --promote    # compte existant -> admin

L'inscription depuis l'interface crée toujours un compte « medecin » : le premier
administrateur se crée ici, les suivants depuis l'écran Administration.
Le mot de passe est demandé deux fois, sans écho : jamais en argument (il resterait dans
l'historique du terminal). La base est celle de l'API (DATABASE_URL du fichier .env,
SQLite data/fetovision.db par défaut).
"""
from __future__ import annotations

import argparse
import getpass
import re
import sys
from collections.abc import Callable
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EMAIL = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
MIN_PASSWORD = 8
ACTOR = "scripts/create_admin.py"


def ask_password(prompt: Callable[[str], str]) -> str:
    password = prompt(f"Mot de passe ({MIN_PASSWORD} caractères au moins) : ")
    if len(password) < MIN_PASSWORD:
        raise SystemExit(f"Mot de passe trop court ({MIN_PASSWORD} caractères au moins).")
    if prompt("Confirmer le mot de passe : ") != password:
        raise SystemExit("Les deux mots de passe sont différents.")
    return password


def main(argv: list[str] | None = None, prompt: Callable[[str], str] = getpass.getpass) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--email", required=True, help="adresse de connexion")
    parser.add_argument("--name", default="", help="nom affiché, ex. « Dr Admin »")
    parser.add_argument("--promote", action="store_true",
                        help="donner le rôle admin à un compte existant (son mot de passe ne change pas)")
    args = parser.parse_args(argv)
    email = args.email.strip().lower()
    if not EMAIL.match(email):
        parser.error(f"adresse e-mail invalide : {args.email}")

    if str(ROOT / "backend") not in sys.path:
        sys.path.insert(0, str(ROOT / "backend"))
    from sqlalchemy import select

    from app.database import SessionLocal, ensure_schema
    from app.models import User
    from app.security import hash_password
    from app.services import audit

    ensure_schema()
    with SessionLocal() as db:
        user = db.scalar(select(User).where(User.email == email))
        if args.promote:
            if user is None:
                print(f"Aucun compte {email} : créez-le sans --promote.")
                return 1
            user.role, user.is_active = "admin", True
            audit.record(db, ACTOR, "compte.modification", "user", user.id, f"{email} · role -> admin")
            db.commit()
            print(f"{email} est maintenant administrateur.")
            return 0
        if user is not None:
            print(f"Le compte {email} existe déjà : relancez avec --promote pour lui donner le rôle admin.")
            return 1
        user = User(email=email, full_name=args.name.strip(), hashed_password=hash_password(ask_password(prompt)),
                    role="admin")
        db.add(user)
        db.flush()
        audit.record(db, ACTOR, "compte.inscription", "user", user.id, f"{email} · admin")
        db.commit()
    print(f"Administrateur {email} créé. Connexion dans l'interface quand AUTH_ENABLED=true.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
