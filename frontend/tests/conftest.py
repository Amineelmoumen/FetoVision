"""L'interface est testée contre la vraie API FastAPI, en mémoire (base SQLite vide, aucun modèle).

Un champ renommé côté API, une route déplacée ou une page qui plante font donc échouer ces
tests dans la CI, avant la fusion.
"""
import os

# Base en mémoire et authentification désactivée AVANT d'importer l'API
os.environ["DATABASE_URL"] = "sqlite://"
os.environ["AUTH_ENABLED"] = "false"

from pathlib import Path  # noqa: E402

import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from streamlit.testing.v1 import AppTest  # noqa: E402

from app.config import settings  # noqa: E402
from app.database import Base, engine  # noqa: E402
from app.main import app  # noqa: E402
from app.services import registry  # noqa: E402
from fetovision_ui import session  # noqa: E402
from fetovision_ui.api import ApiClient  # noqa: E402

FRONTEND = Path(__file__).resolve().parents[1]


@pytest.fixture()
def api_http(tmp_path, monkeypatch):
    """Client HTTP de la vraie API (TestClient FastAPI), avec une base vide."""
    monkeypatch.setattr(settings, "models_dir", tmp_path / "onnx")
    registry.reload_models()
    Base.metadata.drop_all(bind=engine)
    Base.metadata.create_all(bind=engine)
    with TestClient(app) as client:
        yield client
    registry.reload_models()


@pytest.fixture()
def api(api_http) -> ApiClient:
    return ApiClient(api_http)


@pytest.fixture()
def ui(api_http, tmp_path, monkeypatch):
    """Fabrique d'interfaces Streamlit simulées (AppTest) branchées sur l'API en mémoire."""
    monkeypatch.setenv("FETOVISION_DATA_DIR", str(tmp_path / "data"))  # échantillon contrôlé par chaque test

    def start(page: str | None = None, **query: str) -> AppTest:
        at = AppTest.from_file(str(FRONTEND / "streamlit_app.py"), default_timeout=30)
        at.session_state[session.HTTP_KEY] = api_http
        at.run()
        if page:
            for key, value in query.items():
                at.query_params[key] = value
            at.switch_page(page).run()
        assert not at.exception, at.exception
        return at

    return start
