"""Observabilité (séance 1 du cours) : temps de réponse, erreurs, usage de l'IA.

Chaque requête de l'API est mesurée par un middleware (en-tête X-Process-Time-Ms) et
journalisée avec le gabarit de sa route (« /api/patients/{patient_id} », pas l'adresse réelle :
les statistiques regroupent ainsi les appels d'une même route). Le tableau de bord lit ces
journaux via GET /api/stats.
"""
from __future__ import annotations

import logging
import math
from collections.abc import Iterable

from starlette.requests import Request

from ..database import SessionLocal
from ..models import RequestLog

log = logging.getLogger("fetovision.monitoring")
NOT_LOGGED = ("/api/health", "/api/stats", "/docs", "/redoc", "/openapi.json", "/favicon.ico")


def route_of(request: Request) -> str:
    route = request.scope.get("route")
    return getattr(route, "path", None) or "(route inconnue)"


def should_log(request: Request) -> bool:
    path = request.url.path
    return path.startswith("/api/") and not path.startswith(NOT_LOGGED)


def record_request(method: str, route: str, status_code: int, duration_ms: float) -> None:
    """Enregistre une requête ; une panne du journal ne doit jamais faire échouer la requête."""
    try:
        with SessionLocal() as db:
            db.add(RequestLog(method=method, route=route[:255], status_code=status_code,
                              duration_ms=round(duration_ms, 2)))
            db.commit()
    except Exception:  # noqa: BLE001
        log.warning("journal des requêtes indisponible", exc_info=True)


def percentile(values: Iterable[float], q: float) -> float | None:
    """Percentile q (0-100) par interpolation linéaire ; None sans valeur."""
    data = sorted(values)
    if not data:
        return None
    if len(data) == 1:
        return float(data[0])
    rank = (len(data) - 1) * q / 100
    low, high = math.floor(rank), math.ceil(rank)
    return float(data[low] + (data[high] - data[low]) * (rank - low))
