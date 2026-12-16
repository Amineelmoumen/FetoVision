"""Connexion à la base (SQLAlchemy 2) et mise à niveau minimale du schéma."""
from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

from sqlalchemy import create_engine, inspect, text
from sqlalchemy.engine import Engine
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from .config import settings


def make_engine(url: str) -> Engine:
    if url.startswith("sqlite"):
        kwargs: dict = {"connect_args": {"check_same_thread": False}}
        if url in ("sqlite://", "sqlite:///:memory:"):  # base en mémoire (tests)
            from sqlalchemy.pool import StaticPool

            kwargs["poolclass"] = StaticPool
        else:
            Path(url.split("sqlite:///", 1)[1]).parent.mkdir(parents=True, exist_ok=True)
        return create_engine(url, **kwargs)
    return create_engine(url, pool_pre_ping=True)


engine = make_engine(settings.database_url)
SessionLocal = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)


class Base(DeclarativeBase):
    pass


def get_db() -> Iterator[Session]:
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


# Colonnes ajoutées depuis la première version : valeur donnée aux lignes existantes.
ADDED_DEFAULTS = {
    ("users", "is_active"): "TRUE",
    ("measurements", "status"): "'validee'",
}
# Après l'ajout d'une colonne : mise à jour des lignes existantes (mesures de l'IA à valider).
BACKFILL = {
    ("measurements", "status"): "UPDATE measurements SET status = 'a_valider' WHERE source = 'ia'",
}


def ensure_schema(bind: Engine | None = None) -> list[str]:
    """Crée les tables manquantes et ajoute aux tables existantes les colonnes apparues depuis.

    `create_all()` ne modifie jamais une table existante : la base SQLite d'un membre de l'équipe
    ou le volume PostgreSQL de Docker, créés par une version antérieure, n'auraient pas les
    nouvelles colonnes. Migration minimale et idempotente (ajouts seulement) ; un projet en
    production passerait à Alembic. Renvoie les colonnes ajoutées (« table.colonne »).
    """
    from . import models  # noqa: F401  (déclare les tables)

    bind = bind or engine
    Base.metadata.create_all(bind=bind)
    inspector = inspect(bind)
    added = []
    with bind.begin() as conn:
        for table in Base.metadata.sorted_tables:
            existing = {column["name"] for column in inspector.get_columns(table.name)}
            for column in table.columns:
                if column.name in existing:
                    continue
                ddl = f"ALTER TABLE {table.name} ADD COLUMN {column.name} {column.type.compile(dialect=bind.dialect)}"
                default = ADDED_DEFAULTS.get((table.name, column.name))
                if default is not None:
                    ddl += f" DEFAULT {default}"
                conn.execute(text(ddl))
                if (table.name, column.name) in BACKFILL:
                    conn.execute(text(BACKFILL[(table.name, column.name)]))
                added.append(f"{table.name}.{column.name}")
    return added
