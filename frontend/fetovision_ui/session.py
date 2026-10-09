"""État de la session Streamlit : client de l'API, connexion, messages entre deux pages."""
from __future__ import annotations

import httpx
import streamlit as st

from .api import ApiClient, ApiError, new_http_client

HTTP_KEY = "fetovision_http"    # client HTTP de la session (les tests y placent le TestClient de FastAPI)
TOKEN_KEY = "fetovision_token"  # jeton JWT quand l'authentification est activée
FLASH_KEY = "fetovision_flash"


@st.cache_resource(show_spinner=False)
def shared_http_client() -> httpx.Client:
    """Un seul client HTTP (pool de connexions) pour toutes les sessions du serveur Streamlit."""
    return new_http_client()


def client() -> ApiClient:
    http = st.session_state.get(HTTP_KEY) or shared_http_client()
    return ApiClient(http, token=st.session_state.get(TOKEN_KEY))


def login(token: str) -> None:
    st.session_state[TOKEN_KEY] = token


def logout() -> None:
    st.session_state.pop(TOKEN_KEY, None)


def logged_in() -> bool:
    return bool(st.session_state.get(TOKEN_KEY))


def flash(message: str, kind: str = "success") -> None:
    """Message affiché au prochain affichage de page (utile après un changement de page)."""
    st.session_state[FLASH_KEY] = (kind, message)


def show_flash() -> None:
    kind, message = st.session_state.pop(FLASH_KEY, (None, None))
    if kind == "success":
        st.success(message, icon=":material/check_circle:")
    elif kind:
        st.warning(message, icon=":material/info:")


def show_error(exc: ApiError) -> None:
    """Affiche une erreur de l'API ; une session expirée renvoie vers la page de connexion."""
    if exc.status == 401 and logged_in():
        logout()
        flash("Session expirée : reconnectez-vous.", kind="warning")
        st.rerun()
    st.error(exc.message, icon=":material/error:")
