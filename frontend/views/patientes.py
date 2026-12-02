"""Liste des patientes et création d'un dossier (code pseudonyme uniquement)."""
from __future__ import annotations

from datetime import date

import streamlit as st

from fetovision_ui import session
from fetovision_ui.api import ApiError
from fetovision_ui.format import DASH, format_date

DOSSIER = "views/dossier.py"
TERM_WEEKS = 41  # fin de la barre d'avancement de la grossesse

st.title("Patientes")
st.caption("Un dossier par grossesse, identifié par un code pseudonyme. Cliquez sur une ligne pour l'ouvrir.")
session.show_flash()
api = session.client()

try:
    patients = api.list_patients()
except ApiError as exc:
    session.show_error(exc)
    st.stop()

# le formulaire reste replié quand la liste existe : la liste est l'écran principal (sauf depuis
# le bouton « Créer un dossier » de l'accueil, qui arrive avec ?nouvelle=1)
with st.expander("Nouvelle patiente", expanded=not patients or st.query_params.get("nouvelle") == "1",
                 icon=":material/person_add:"):
    with st.form("nouvelle_patiente", clear_on_submit=True, border=False):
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

if not patients:
    st.info("Aucune patiente pour l'instant. Ajoutez la première avec son code ci-dessus.")
    st.stop()

search = st.text_input("Rechercher", placeholder="Rechercher un code patiente", icon=":material/search:",
                       label_visibility="collapsed")
shown = [p for p in patients if search.strip().lower() in p["code"].lower()]
if not shown:
    st.info(f"Aucune patiente dont le code contient « {search.strip()} ».")
    st.stop()


def _open_selected() -> None:
    cells = st.session_state["table_patientes"].selection.cells
    if cells:
        st.session_state["ouvrir_patiente"] = shown[cells[0][0]]["id"]


st.dataframe(
    [{"Code": p["code"], "Dernières règles": format_date(p["lmp_date"]),
      "Terme aujourd'hui": p["ga_today_label"] or DASH, "Avancement": p["ga_today_weeks"],
      "Examens": p["exam_count"]} for p in shown],
    hide_index=True, on_select=_open_selected, selection_mode="single-cell", key="table_patientes",
    column_config={"Avancement": st.column_config.ProgressColumn(
        "Avancement", min_value=0, max_value=TERM_WEEKS, format="%.0f SA",
        help=f"Terme d'aujourd'hui sur {TERM_WEEKS} SA (vide sans DDR)")},
)
st.caption(f"{len(shown)} patiente(s) sur {len(patients)} · cliquez sur une ligne pour ouvrir le dossier.")

target = st.session_state.pop("ouvrir_patiente", None)
if target is not None:
    st.switch_page(DOSSIER, query_params={"id": str(target)})
