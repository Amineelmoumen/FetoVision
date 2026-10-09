"""Connexion des médecins (quand l'API est lancée avec AUTH_ENABLED=true)."""
from __future__ import annotations

import streamlit as st

from fetovision_ui import session
from fetovision_ui.api import ApiError

st.title("FetoVision")
st.caption("Suivi de grossesse par vision artificielle · accès réservé aux praticiens")
session.show_flash()
api = session.client()

with st.form("connexion"):
    email = st.text_input("E-mail", autocomplete="username")
    password = st.text_input("Mot de passe", type="password", autocomplete="current-password",
                             help="8 caractères au minimum.")
    left, right = st.columns(2)
    sign_in = left.form_submit_button("Se connecter", type="primary", icon=":material/login:", width="stretch")
    sign_up = right.form_submit_button("Créer un compte", icon=":material/person_add:", width="stretch")

if sign_in or sign_up:
    if not email or len(password) < 8:
        st.error("Renseignez l'e-mail et un mot de passe d'au moins 8 caractères.")
    else:
        try:
            if sign_up:
                api.register(email, password)
            session.login(api.login(email, password))
        except ApiError as exc:
            st.error(exc.message, icon=":material/error:")
        else:
            st.rerun()
