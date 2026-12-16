"""Comptes et audit (administrateurs) : rôles, activation des comptes, journal de traçabilité.

L'API vérifie elle-même chaque droit (403) et refuse de retirer le dernier administrateur actif
ou ses propres droits (409) : l'écran se contente d'afficher sa réponse.
"""
from __future__ import annotations

import streamlit as st

from fetovision_ui import session, ui
from fetovision_ui.api import ApiError
from fetovision_ui.format import format_datetime

ROLES = {"medecin": "Médecin", "admin": "Administrateur"}
ACTION_GROUPS = {"Toutes les actions": None, "Comptes et connexions": "compte.", "Dossiers": "patiente.",
                 "Examens": "examen.", "Mesures (validation de l'IA)": "mesure.", "Modèles": "modeles.",
                 "Automatisations": "automatisation."}

api = session.client()
st.title("Comptes et audit")
st.caption("Qui peut faire quoi, et qui a fait quoi : rôles des comptes et journal de chaque action.")
session.show_flash()
if not session.is_admin():
    st.warning("Écran réservé aux administrateurs.", icon=":material/lock:")
    st.stop()

offset = st.context.timezone_offset
accounts, journal = st.tabs(["Comptes", "Journal d'audit"])

with accounts:
    try:
        users = api.users()
    except ApiError as exc:
        session.show_error(exc)
        st.stop()
    if not users:
        st.html(ui.empty("Aucun compte : l'authentification est désactivée (poste local). Activez AUTH_ENABLED, "
                         "puis créez le premier administrateur avec scripts/create_admin.py.", "person_off"))
    else:
        st.caption("Modifiez le rôle ou l'activation dans le tableau, puis enregistrez. Un compte désactivé ne peut "
                   "plus se connecter et sa session en cours est refusée.")
        rows = [{"id": u["id"], "E-mail": u["email"], "Nom": u["full_name"], "Rôle": ROLES.get(u["role"], u["role"]),
                 "Actif": u["is_active"], "Créé le": format_datetime(u["created_at"], offset),
                 "Dernière connexion": format_datetime(u["last_login_at"], offset)} for u in users]
        edited = st.data_editor(
            rows, hide_index=True, width="stretch", key="comptes", disabled=["id", "E-mail", "Créé le",
                                                                             "Dernière connexion"],
            column_config={"id": None,
                           "Rôle": st.column_config.SelectboxColumn("Rôle", options=list(ROLES.values()),
                                                                    required=True),
                           "Actif": st.column_config.CheckboxColumn("Actif")})
        changes = []
        for before, after in zip(rows, edited):
            patch = {}
            if after["Rôle"] != before["Rôle"]:
                patch["role"] = next(k for k, v in ROLES.items() if v == after["Rôle"])
            if after["Actif"] != before["Actif"]:
                patch["is_active"] = after["Actif"]
            if (after["Nom"] or "") != (before["Nom"] or ""):
                patch["full_name"] = after["Nom"] or ""
            if patch:
                changes.append((before, patch))
        if st.button("Enregistrer les modifications", type="primary", icon=":material/save:", disabled=not changes):
            errors = []
            for before, patch in changes:
                try:
                    api.update_user(before["id"], **patch)
                except ApiError as exc:
                    errors.append(f"{before['E-mail']} : {exc.message}")
            if errors:
                for error in errors:
                    st.error(error, icon=":material/error:")
            else:
                session.flash(f"{len(changes)} compte(s) modifié(s).")
                st.rerun()

with journal:
    group_box, actor_box = st.columns(2)
    group = group_box.selectbox("Actions", list(ACTION_GROUPS))
    actor = actor_box.text_input("Auteur", placeholder="E-mail exact (vide : tous)")
    try:
        events = api.audit(ACTION_GROUPS[group], actor.strip().lower() or None, limit=300)
    except ApiError as exc:
        session.show_error(exc)
        st.stop()
    if not events:
        st.html(ui.empty("Aucune action enregistrée pour ce filtre.", "history"))
    else:
        st.dataframe([{"Date": format_datetime(e["at"], offset), "Auteur": e["actor"], "Action": e["action_label"],
                       "Détail": e["detail"]} for e in events], hide_index=True, width="stretch",
                     column_config={"Détail": st.column_config.TextColumn("Détail", width="large")})
        st.caption(f"{len(events)} action(s), des plus récentes aux plus anciennes (300 au plus).")
