"""Patientes : recherche (côté API), filtres de suivi, création d'un dossier (code pseudonyme uniquement)."""
from __future__ import annotations

import streamlit as st

from fetovision_ui import dialogs, session
from fetovision_ui.api import ApiError
from fetovision_ui.format import DASH, TRIMESTERS, format_date, grams, percentile

DOSSIER = "views/dossier.py"
TERM_WEEKS = 41  # fin de la barre d'avancement de la grossesse
FILTERS = {"Toutes": None, "Mesures à valider": "pending", "Alertes de croissance": "alert", "Sans DDR": "no_lmp"}
GROWTH_SHORT = {"sga_severe": "PAG < p3", "sga": "PAG < p10", "lga": "GAG > p90", "normal": "p10 à p90"}


def next_scan(window: dict | None) -> str:
    """« T2 : 20 à 24 SA » (le détail et les dates sont dans le dossier)."""
    if not window:
        return DASH
    return f"{window['key']} : {window['start_weeks']:.0f} à {window['end_weeks'] - 1:.0f} SA"

api = session.client()
title, action = st.columns([3, 1], vertical_alignment="bottom")
title.title("Patientes")
title.caption("Un dossier par grossesse, identifié par un code pseudonyme. Cliquez sur une ligne pour l'ouvrir.")
with action.container(horizontal=True, horizontal_alignment="right"):
    if st.button("Nouvelle patiente", type="primary", icon=":material/person_add:"):
        dialogs.open_dialog("nouvelle_patiente")
        st.rerun()
session.show_flash()
if st.query_params.get("nouvelle") == "1":  # arrivée depuis le raccourci de l'accueil
    del st.query_params["nouvelle"]
    dialogs.open_dialog("nouvelle_patiente")

search_box, filter_box = st.columns([2, 3], vertical_alignment="center")
search = search_box.text_input("Rechercher", placeholder="Rechercher un code patiente", icon=":material/search:",
                               label_visibility="collapsed")
chosen_filter = filter_box.segmented_control("Filtre", list(FILTERS), default="Toutes", required=True,
                                             label_visibility="collapsed")
try:
    patients = api.list_patients(q=search)  # la recherche est faite par l'API (?q=)
except ApiError as exc:
    session.show_error(exc)
    st.stop()


def keep(p: dict) -> bool:
    wanted = FILTERS[chosen_filter]
    if wanted == "pending":
        return p["pending_reviews"] > 0
    if wanted == "alert":
        return bool(p.get("growth") and p["growth"]["alert"])
    if wanted == "no_lmp":
        return p["lmp_date"] is None
    return True


shown = [p for p in patients if keep(p)]
if not patients and not search.strip():
    st.info("Aucune patiente pour l'instant : créez le premier dossier avec « Nouvelle patiente ».",
            icon=":material/info:")
elif not patients:
    st.info(f"Aucune patiente dont le code contient « {search.strip()} ».", icon=":material/search_off:")
elif not shown:
    st.info(f"Aucune patiente dans « {chosen_filter} ».", icon=":material/filter_alt_off:")
else:
    def _open_selected() -> None:
        rows = st.session_state["table_patientes"].selection.rows
        if rows:
            st.session_state["ouvrir_patiente"] = shown[rows[0]]["id"]

    st.dataframe(
        [{"Code": p["code"],
          "Terme aujourd'hui": p["ga_today_label"] or DASH,
          "Avancement": p["ga_today_weeks"],
          "Trimestre": TRIMESTERS.get(p.get("trimester"), DASH),
          "Dernier examen": format_date(p.get("last_exam_date")),
          "Dernier EPF": grams(p.get("last_efw_g")),
          "Percentile": percentile(p.get("last_efw_percentile")),
          "Croissance": GROWTH_SHORT.get((p.get("growth") or {}).get("code"), DASH),
          "À valider": p["pending_reviews"],
          "Prochaine échographie": next_scan(p.get("next_window"))} for p in shown],
        hide_index=True, on_select=_open_selected, selection_mode="single-row", key="table_patientes",
        column_config={
            "Avancement": st.column_config.ProgressColumn(
                "Avancement", min_value=0, max_value=TERM_WEEKS, format="%.0f SA",
                help=f"Terme d'aujourd'hui sur {TERM_WEEKS} SA (vide sans DDR)"),
            "À valider": st.column_config.NumberColumn("À valider", help="Mesures de l'IA en attente de validation",
                                                       format="%d"),
        })
    st.caption(f"{len(shown)} patiente(s) sur {len(patients)} · sélectionnez une ligne pour ouvrir le dossier.")

target = st.session_state.pop("ouvrir_patiente", None)
if target is not None:
    st.switch_page(DOSSIER, query_params={"id": str(target)})

dialogs.show(api)
