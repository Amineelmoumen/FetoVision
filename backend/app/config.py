"""Configuration lue depuis les variables d'environnement ou le fichier .env à la racine."""
from __future__ import annotations

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=str(ROOT / ".env"), env_file_encoding="utf-8", extra="ignore")

    # SQLite en local (aucune installation), PostgreSQL avec Docker
    database_url: str = f"sqlite:///{(ROOT / 'data' / 'fetovision.db').as_posix()}"
    models_dir: Path = ROOT / "models" / "onnx"
    auth_enabled: bool = False
    allow_registration: bool = True
    jwt_secret: str = "dev-secret-fetovision-a-changer-en-production-0000"
    jwt_expire_minutes: int = 480
    cors_origins: str = "http://localhost:5173,http://127.0.0.1:5173"
    max_upload_mb: int = 25

    @property
    def cors_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]


settings = Settings()
