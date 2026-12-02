"""FetoVision - interface Streamlit pour les praticiens.

    streamlit run streamlit_app.py           # depuis frontend/ (ou start_frontend.bat)

L'interface appelle l'API FastAPI (start_backend.bat) à l'adresse FETOVISION_API_URL
(défaut : http://127.0.0.1:8000). Elle ne fait aucun calcul clinique elle-même.
"""
from __future__ import annotations

from pathlib import Path

import streamlit as st

from fetovision_ui import session
from fetovision_ui.api import ApiError, api_url

HERE = Path(__file__).resolve().parent
MODEL_NAMES = {"planes": "plans", "head": "tête", "structures": "structures", "abdomen": "abdomen"}

st.set_page_config(page_title="FetoVision", page_icon=":material/pregnancy:", layout="wide")
st.logo(str(HERE / "static" / "logo.svg"), size="large")
st.html(HERE / "static" / "style.css")

api = session.client()
try:
    health, offline = api.health(), None
except ApiError as exc:
    health, offline = None, exc

if health and health["auth_enabled"] and not session.logged_in():
    pages = [st.Page("views/connexion.py", title="Connexion", icon=":material/login:")]
else:
    pages = [
        st.Page("views/accueil.py", title="Accueil", icon=":material/home:", default=True),
        st.Page("views/patientes.py", title="Patientes", icon=":material/groups:", url_path="patientes"),
        st.Page("views/dossier.py", title="Dossier patiente", icon=":material/folder_shared:", url_path="dossier"),
        st.Page("views/analyse.py", title="Analyser une échographie", icon=":material/image_search:",
                url_path="analyse"),
        st.Page("views/modeles.py", title="Modèles et données", icon=":material/model_training:",
                url_path="modeles"),
    ]
# navigation en haut : toute la largeur reste aux pages, sur ordinateur comme sur tablette
page = st.navigation(pages, position="top")

# bandeau de chaque écran : mention « aide à la décision » (ENF-02), état de l'API, déconnexion
with st.container(horizontal=True, vertical_alignment="center", gap="medium"):
    st.caption(":material/info: Aide à la décision : toute mesure et toute interprétation doivent être validées "
               "par un médecin.", width="stretch")
    if health:
        models = ", ".join(MODEL_NAMES.get(m, m) for m in health["models"]) or "aucun"
        st.caption(f":green[●] API connectée ({health['database_backend']}) · modèles : {models}", width="content")
    if health and health["auth_enabled"] and session.logged_in():
        if st.button("Se déconnecter", icon=":material/logout:", type="tertiary"):
            session.logout()
            st.rerun()

if offline is not None:
    st.title("FetoVision")
    st.error(f"{offline.message} (adresse : {api_url()})", icon=":material/cloud_off:")
    st.stop()

page.run()
