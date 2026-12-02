"""Client de l'API FastAPI utilisé par l'interface Streamlit.

L'adresse de l'API vient de la variable FETOVISION_API_URL (défaut : http://127.0.0.1:8000,
l'API lancée par start_backend.bat). Avec Docker Compose, elle vaut http://backend:8000.

Dans les tests, `http` reçoit le TestClient de FastAPI : l'interface appelle alors la vraie
API en mémoire, ce qui vérifie le contrat entre les deux (routes, méthodes, champs).
"""
from __future__ import annotations

import os
from datetime import date
from typing import Any

import httpx

DEFAULT_API_URL = "http://127.0.0.1:8000"
UNREACHABLE = "API injoignable. Lancez le backend (start_backend.bat) puis réessayez."


class ApiError(Exception):
    """Erreur renvoyée par l'API (status = code HTTP, 0 si l'API ne répond pas)."""

    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status
        self.message = message


def api_url() -> str:
    return os.environ.get("FETOVISION_API_URL", DEFAULT_API_URL).rstrip("/")


def new_http_client() -> httpx.Client:
    return httpx.Client(base_url=api_url(), timeout=httpx.Timeout(60.0, connect=5.0))


def _detail(res: httpx.Response) -> str:
    """Message lisible à partir de la réponse d'erreur de FastAPI."""
    try:
        detail = res.json().get("detail")
    except (ValueError, AttributeError):
        return res.reason_phrase or f"Erreur {res.status_code}"
    if isinstance(detail, str):
        return detail
    if isinstance(detail, list):  # erreurs de validation (422)
        parts = []
        for err in detail:
            if not isinstance(err, dict):
                continue
            field = ".".join(str(x) for x in err.get("loc", [])[1:])
            parts.append(f"{field} : {err.get('msg', '')}" if field else str(err.get("msg", "")))
        return " ; ".join(parts) or "Requête invalide"
    return str(detail or res.reason_phrase)


class ApiClient:
    """Appels de l'API FetoVision. Toutes les méthodes lèvent ApiError en cas d'échec."""

    def __init__(self, http: httpx.Client | None = None, token: str | None = None):
        self.http = http if http is not None else new_http_client()
        self.token = token

    # -- requêtes ---------------------------------------------------------------
    def _request(self, method: str, path: str, **kwargs: Any) -> httpx.Response:
        headers = {"Authorization": f"Bearer {self.token}"} if self.token else {}
        try:
            res = self.http.request(method, f"/api{path}", headers=headers, **kwargs)
        except httpx.TransportError:
            raise ApiError(0, UNREACHABLE) from None
        if res.is_error:
            raise ApiError(res.status_code, _detail(res))
        return res

    def _json(self, method: str, path: str, **kwargs: Any) -> Any:
        res = self._request(method, path, **kwargs)
        return None if res.status_code == 204 else res.json()

    # -- système ----------------------------------------------------------------
    def health(self) -> dict:
        return self._json("GET", "/health")

    # -- patientes ----------------------------------------------------------------
    def list_patients(self) -> list[dict]:
        return self._json("GET", "/patients")

    def create_patient(self, code: str, lmp_date: date | None = None) -> dict:
        body = {"code": code.strip(), "lmp_date": lmp_date.isoformat() if lmp_date else None}
        return self._json("POST", "/patients", json=body)

    def get_patient(self, patient_id: int) -> dict:
        return self._json("GET", f"/patients/{patient_id}")

    def delete_patient(self, patient_id: int) -> None:
        self._json("DELETE", f"/patients/{patient_id}")

    # -- examens ----------------------------------------------------------------
    def list_exams(self, patient_id: int) -> list[dict]:
        return self._json("GET", f"/patients/{patient_id}/exams")

    def create_exam(self, patient_id: int, exam_date: date, measurements: list[dict], notes: str = "") -> dict:
        body = {"exam_date": exam_date.isoformat(), "notes": notes, "measurements": measurements}
        return self._json("POST", f"/patients/{patient_id}/exams", json=body)

    def delete_exam(self, patient_id: int, exam_id: int) -> None:
        self._json("DELETE", f"/patients/{patient_id}/exams/{exam_id}")

    def growth(self, patient_id: int) -> dict:
        return self._json("GET", f"/patients/{patient_id}/growth")

    def report_pdf(self, patient_id: int, exam_id: int) -> bytes:
        return self._request("GET", f"/patients/{patient_id}/exams/{exam_id}/report.pdf").content

    # -- analyse d'image ------------------------------------------------------------
    def analyze(self, filename: str, content: bytes, pixel_size_mm: float | None = None,
                force_head: bool = False, target: str = "auto") -> dict:
        """`target` : auto (selon le plan reconnu), tete ou abdomen."""
        data = {"force_head": str(force_head).lower(), "target": target}
        if pixel_size_mm:
            data["pixel_size_mm"] = str(pixel_size_mm)
        files = {"file": (filename, content, "application/octet-stream")}
        return self._json("POST", "/analyze", files=files, data=data)

    def models(self) -> dict:
        return self._json("GET", "/models")

    def reload_models(self) -> dict:
        return self._json("POST", "/models/reload")

    # -- comptes ----------------------------------------------------------------
    def login(self, email: str, password: str) -> str:
        """Renvoie le jeton JWT et le garde pour les appels suivants."""
        res = self._json("POST", "/auth/token", data={"username": email, "password": password})
        self.token = res["access_token"]
        return self.token

    def register(self, email: str, password: str, full_name: str = "") -> dict:
        body = {"email": email, "password": password, "full_name": full_name}
        return self._json("POST", "/auth/register", json=body)

    def me(self) -> dict | None:
        return self._json("GET", "/auth/me")
