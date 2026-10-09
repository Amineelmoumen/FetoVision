"""Liste des patientes et création d'un dossier (code pseudonyme uniquement)."""
from __future__ import annotations

from datetime import date

import streamlit as st

from fetovision_ui import session
from fetovision_ui.api import ApiError
from fetovision_ui.format import DASH, format_date

DOSSIER = "views/dossier.py"

st.title("Patientes")
session.show_flash()
api = session.client()

with st.form("nouvelle_patiente", clear_on_submit=True, border=True):
    st.subheader("Nouvelle patiente")
    left, right = st.columns(2)
    code = left.text_input("Code patiente", max_chars=64, placeholder="P-0001",
                           help="Pseudonyme uniquement : jamais de nom ni de numéro de CIN.")
    lmp = right.date_input("Date des dernières règles (DDR)", value=None, format="DD/MM/YYYY",
                           max_value=date.today(), help="Référence pour l'âge gestationnel (facultative).")
    if st.form_submit_button("Ajouter la patiente", type="primary", icon=":material/person_add:"):
        if not code or not code.strip():
            st.error("Le code patiente est obligatoire.")
        else:
            try:
                patient = api.create_patient(code, lmp)
            except ApiError as exc:
                session.show_error(exc)
            else:
                session.flash(f"Dossier {patient['code']} créé.")
                st.switch_page(DOSSIER, query_params={"id": str(patient["id"])})

try:
    patients = api.list_patients()
except ApiError as exc:
    session.show_error(exc)
    st.stop()

if not patients:
    st.info("Aucune patiente pour l'instant. Ajoutez la première avec son code ci-dessus.")
    st.stop()


def _open_selected() -> None:
    rows = st.session_state["table_patientes"].selection.rows
    if rows:
        st.session_state["ouvrir_patiente"] = patients[rows[0]]["id"]


st.dataframe(
    [{"Code": p["code"], "Dernières règles": format_date(p["lmp_date"]),
      "Terme aujourd'hui": p["ga_today_label"] or DASH, "Examens": p["exam_count"]} for p in patients],
    hide_index=True, on_select=_open_selected, selection_mode="single-row", key="table_patientes",
)
st.caption("Cochez la case d'une ligne pour ouvrir le dossier de la patiente.")

target = st.session_state.pop("ouvrir_patiente", None)
if target is not None:
    st.switch_page(DOSSIER, query_params={"id": str(target)})
