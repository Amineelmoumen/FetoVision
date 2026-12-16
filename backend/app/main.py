"""Point d'entrée de l'API FetoVision.

Lancement en local (environnement activé, depuis la racine du repo) :
    uvicorn app.main:app --reload --app-dir backend
Documentation interactive : http://localhost:8000/docs (et /redoc)
"""
from __future__ import annotations

import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy import text
from starlette.concurrency import run_in_threadpool

from . import __version__
from .config import settings
from .database import engine, ensure_schema
from .routers import admin, analysis, auth, automation, patients, stats, worklist
from .services import monitoring, registry

DISCLAIMER = ("Outil d'aide à la décision (projet académique) : toute mesure et toute interprétation "
              "doivent être validées par un médecin.")
TAGS = [
    {"name": "authentification", "description": "Comptes, connexion (JWT) et compte connecté."},
    {"name": "patientes", "description": "Dossiers, examens, mesures et validation des propositions de l'IA."},
    {"name": "poste de travail", "description": "Mesures à valider, alertes de croissance, échographies à faire."},
    {"name": "analyse", "description": "Analyse d'une échographie par les modèles ONNX."},
    {"name": "suivi", "description": "Tableau de bord : usage, temps de réponse, qualité de l'IA."},
    {"name": "automatisation", "description": "Événements envoyés au workflow n8n."},
    {"name": "administration", "description": "Comptes et journal d'audit (administrateurs)."},
    {"name": "système", "description": "État de l'API."},
]


@asynccontextmanager
async def lifespan(_: FastAPI):
    ensure_schema(engine)  # tables manquantes + colonnes ajoutées depuis la première version
    yield


app = FastAPI(title="FetoVision API", version=__version__, lifespan=lifespan, openapi_tags=TAGS,
              description="Suivi de grossesse par vision artificielle. " + DISCLAIMER)
app.add_middleware(CORSMiddleware, allow_origins=settings.cors_list, allow_credentials=True,
                   allow_methods=["*"], allow_headers=["*"], expose_headers=["X-Process-Time-Ms", "X-Total-Count"])


@app.middleware("http")
async def observe(request: Request, call_next):
    """Mesure chaque requête (en-tête X-Process-Time-Ms) et la journalise pour le tableau de bord."""
    start = time.perf_counter()
    try:
        response = await call_next(request)
    except Exception:
        if monitoring.should_log(request):
            await run_in_threadpool(monitoring.record_request, request.method, monitoring.route_of(request), 500,
                                    (time.perf_counter() - start) * 1000)
        raise
    duration = (time.perf_counter() - start) * 1000
    response.headers["X-Process-Time-Ms"] = f"{duration:.1f}"
    if monitoring.should_log(request):
        await run_in_threadpool(monitoring.record_request, request.method, monitoring.route_of(request),
                                response.status_code, duration)
    return response


for router in (auth.router, worklist.router, patients.router, analysis.router, stats.router, automation.router,
               admin.router):
    app.include_router(router)


@app.get("/api/health", tags=["système"])
def health() -> dict:
    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        db_status = "ok"
    except Exception as exc:  # noqa: BLE001
        db_status = f"erreur : {exc.__class__.__name__}"
    return {"status": "ok", "version": __version__, "database": db_status,
            "database_backend": engine.dialect.name, "models": sorted(registry.get_models()),
            "auth_enabled": settings.auth_enabled, "allow_registration": settings.allow_registration,
            "automation_enabled": bool(settings.n8n_webhook_url), "disclaimer": DISCLAIMER}
