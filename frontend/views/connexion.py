"""Connexion des praticiens (API lancée avec AUTH_ENABLED=true).

Séance 6 : le mot de passe part une seule fois vers POST /api/auth/token ; l'interface garde
ensuite le jeton JWT dans la session (jamais le mot de passe) et l'envoie à chaque appel.
"""
from __future__ import annotations

import streamlit as st

from fetovision_ui import session, ui
from fetovision_ui.api import ApiError

api = session.client()
health = api.health()

art, form = st.columns([1.1, 1], gap="large", vertical_alignment="center")
with art:
    st.html(ui.hero("Des mesures proposées par l'IA, une décision qui reste celle du médecin.", [
        "Plan reconnu, contours de la tête et de l'abdomen, biométrie en millimètres",
        "Chaque mesure de l'IA attend votre validation, votre correction ou votre rejet",
        "Dossiers pseudonymisés, chaque action tracée dans le journal d'audit",
    ]))

with form:
    st.title("Connexion")
    st.caption("Accès réservé aux praticiens du cabinet.")
    session.show_flash()
    tabs = ["Se connecter", "Créer un compte"] if health.get("allow_registration") else ["Se connecter"]
    for tab, name in zip(st.tabs(tabs), tabs):
        with tab, st.form(f"form_{name}", border=False):
            full_name = st.text_input("Nom affiché", placeholder="Dr Sara Amrani", max_chars=255) \
                if name == "Créer un compte" else ""
            email = st.text_input("E-mail", autocomplete="username", key=f"email_{name}")
            password = st.text_input("Mot de passe", type="password", key=f"password_{name}",
                                     autocomplete="current-password" if name == "Se connecter" else "new-password",
                                     help="8 caractères au minimum.")
            submitted = st.form_submit_button(name, type="primary", width="stretch",
                                              icon=":material/login:" if name == "Se connecter"
                                              else ":material/person_add:")
        if submitted:
            if not email or len(password) < 8:
                st.error("Renseignez l'e-mail et un mot de passe d'au moins 8 caractères.")
            else:
                try:
                    if name == "Créer un compte":
                        api.register(email, password, full_name)
                    session.login(api.login(email, password))
                except ApiError as exc:
                    st.error("E-mail ou mot de passe incorrect." if exc.status == 401 else exc.message,
                             icon=":material/error:")
                else:
                    st.rerun()
    if health.get("allow_registration"):
        st.caption("Un nouveau compte a le rôle « médecin » ; un administrateur peut ensuite le promouvoir.")
