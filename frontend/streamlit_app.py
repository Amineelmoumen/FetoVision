"""FetoVision - interface Streamlit pour les praticiens.

    streamlit run streamlit_app.py           # depuis frontend/ (ou start_frontend.bat)

L'interface appelle l'API FastAPI (start_backend.bat) à l'adresse FETOVISION_API_URL
(défaut : http://127.0.0.1:8000). Elle ne fait aucun calcul clinique elle-même.

Navigation selon le rôle (séance 6) : les écrans d'administration n'apparaissent qu'aux
administrateurs ; l'API refuse de toute façon (403) ce que le rôle ne permet pas.
"""
from __future__ import annotations

from pathlib import Path

import streamlit as st

from fetovision_ui import session, theme, ui
from fetovision_ui.api import ApiError, api_url

HERE = Path(__file__).resolve().parent
MODEL_NAMES = {"planes": "plans", "head": "tête", "structures": "structures", "abdomen": "abdomen"}

st.set_page_config(page_title="FetoVision", page_icon=str(HERE / "static" / "logo_icon.svg"), layout="wide")
st.logo(str(HERE / "static" / "logo.svg"), size="large", icon_image=str(HERE / "static" / "logo_icon.svg"))
theme.inject()

api = session.client()
try:
    health, offline = api.health(), None
except ApiError as exc:
    health, offline = None, exc

needs_login = bool(health and health["auth_enabled"] and not session.logged_in())
user = session.current_user(api) if health and not needs_login else None
if health and health["auth_enabled"] and user is None:
    needs_login = True

if needs_login:
    pages: list | dict = [st.Page("views/connexion.py", title="Connexion", icon=":material/login:")]
else:
    pages = {
        "Clinique": [
            st.Page("views/accueil.py", title="Poste de travail", icon=":material/space_dashboard:", default=True),
            st.Page("views/patientes.py", title="Patientes", icon=":material/groups:", url_path="patientes"),
            st.Page("views/dossier.py", title="Dossier patiente", icon=":material/folder_shared:",
                    url_path="dossier"),
            st.Page("views/analyse.py", title="Analyser une échographie", icon=":material/frame_inspect:",
                    url_path="analyse"),
        ],
        "Pilotage": [
            st.Page("views/tableau.py", title="Tableau de bord", icon=":material/monitoring:", url_path="tableau"),
            st.Page("views/modeles.py", title="Modèles et données", icon=":material/model_training:",
                    url_path="modeles"),
        ],
    }
    if session.is_admin():
        pages["Administration"] = [
            st.Page("views/automatisations.py", title="Automatisations", icon=":material/conversion_path:",
                    url_path="automatisations"),
            st.Page("views/administration.py", title="Comptes et audit", icon=":material/admin_panel_settings:",
                    url_path="administration"),
        ]
page = st.navigation(pages, position="sidebar")

with st.sidebar:
    if user:
        st.html(ui.identity(user))
    theme.theme_switch()
    if health:
        models = ", ".join(MODEL_NAMES.get(m, m) for m in health["models"]) or "aucun modèle"
        st.html(ui.status_line(f"API connectée ({health['database_backend']}), {models}"))
    else:
        st.html(ui.status_line("API injoignable", online=False))
    if health and health["auth_enabled"] and session.logged_in():
        if st.button("Se déconnecter", icon=":material/logout:", type="tertiary", width="stretch"):
            session.logout()
            st.rerun()
    st.html(ui.disclaimer("Aide à la décision : toute mesure et toute interprétation doivent être validées par "
                          "un médecin."))

if offline is not None:
    st.title("FetoVision")
    st.error(f"{offline.message} (adresse : {api_url()})", icon=":material/cloud_off:")
    st.stop()

page.run()
