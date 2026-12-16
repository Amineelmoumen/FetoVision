"""Dépendances FastAPI partagées par les routes (séance 3 : Depends)."""
from __future__ import annotations

from dataclasses import dataclass

from fastapi import Query


@dataclass(frozen=True)
class Page:
    limit: int
    offset: int


def pagination(limit: int = Query(100, ge=1, le=500, description="Nombre maximal de résultats"),
               offset: int = Query(0, ge=0, description="Nombre de résultats à sauter (pages suivantes)")) -> Page:
    """Pagination commune aux listes : ?limit=…&offset=… (bornes vérifiées : 422 sinon)."""
    return Page(limit=limit, offset=offset)
