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
    cors_origins: str = "http://localhost:8501,http://127.0.0.1:8501"
    max_upload_mb: int = 25

    # Automatisation n8n (TP4) : webhook appelé à chaque nouvel examen et alerte de croissance.
    # Vide : les événements sont seulement journalisés (écran « Automatisations »).
    n8n_webhook_url: str = ""
    n8n_secret: str = ""          # envoyé dans l'en-tête X-FetoVision-Secret, vérifié par le workflow
    n8n_timeout_s: float = 5.0
    ui_url: str = "http://localhost:8501"  # liens vers le dossier dans les e-mails d'alerte

    @property
    def cors_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]


settings = Settings()
