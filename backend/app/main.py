"""Point d'entrée de l'API FetoVision.

Lancement en local (environnement activé, depuis la racine du repo) :
    uvicorn app.main:app --reload --app-dir backend
Documentation interactive : http://localhost:8000/docs
"""
from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy import text

from . import __version__
from .config import settings
from .database import Base, engine
from .routers import analysis, auth, patients
from .services import registry

DISCLAIMER = ("Outil d'aide à la décision (projet académique) : toute mesure et toute interprétation "
              "doivent être validées par un médecin.")


@asynccontextmanager
async def lifespan(_: FastAPI):
    Base.metadata.create_all(bind=engine)
    yield


app = FastAPI(title="FetoVision API", version=__version__, lifespan=lifespan,
              description="Suivi de grossesse par vision artificielle. " + DISCLAIMER)
app.add_middleware(CORSMiddleware, allow_origins=settings.cors_list, allow_credentials=True,
                   allow_methods=["*"], allow_headers=["*"])
app.include_router(auth.router)
app.include_router(patients.router)
app.include_router(analysis.router)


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
            "auth_enabled": settings.auth_enabled, "disclaimer": DISCLAIMER}
