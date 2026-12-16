"""Poste de travail : ce qui attend une décision du médecin, puis les raccourcis du quotidien."""
from __future__ import annotations

from datetime import date
from itertools import groupby

import streamlit as st

from fetovision_ui import dialogs, session, ui
from fetovision_ui.api import ApiError
from fetovision_ui.format import MEASURE_LABELS, count, decimal, format_date, ga_label, grams, model_label, percentile

PATIENTES, DOSSIER, ANALYSE = "views/patientes.py", "views/dossier.py", "views/analyse.py"
DAYS = ["lundi", "mardi", "mercredi", "jeudi", "vendredi", "samedi", "dimanche"]
MONTHS = ["janvier", "février", "mars", "avril", "mai", "juin", "juillet", "août", "septembre", "octobre",
          "novembre", "décembre"]

api = session.client()
today = date.today()
st.title("Poste de travail")
st.caption(f"{DAYS[today.weekday()].capitalize()} {today.day} {MONTHS[today.month - 1]} {today.year}. "
           "Les décisions qui vous attendent d'abord, puis les raccourcis.")
session.show_flash()

try:
    work = api.worklist(limit=50)
    patients = api.list_patients()
except ApiError as exc:
    session.show_error(exc)
    st.stop()

pending, alerts, due = work["pending"], work["alerts"], work["due"]
st.html(ui.strip([
    ("pending_actions", count(len(pending)), "mesures de l'IA à valider", "wait" if pending else None),
    ("monitor_heart", count(len(alerts)), "alertes de croissance", "alert" if alerts else None),
    ("event_upcoming", count(len(due)), "échographies à programmer", "accent" if due else None),
    ("groups", count(len(patients)), "patientes suivies", None),
]))


def open_file(patient_id: int, key: str) -> None:
    if st.button("Ouvrir le dossier", key=key, icon=":material/folder_open:", type="tertiary"):
        st.switch_page(DOSSIER, query_params={"id": str(patient_id)})


queue, side = st.columns([3, 2], gap="large")
with queue:
    st.subheader("Mesures de l'IA à valider")
    if not pending:
        st.html(ui.empty("Aucune mesure en attente : tout ce que l'IA a proposé a été revu.", "task_alt",
                         positive=True))
    for (patient_id, exam_id), items in groupby(pending, key=lambda p: (p["patient_id"], p["exam_id"])):
        items = list(items)
        first = items[0]
        with st.container(border=True, key=f"fv-row-exam-{exam_id}"):
            values = [ui.readout(MEASURE_LABELS[i["measurement"]["kind"]], decimal(i["measurement"]["value_mm"]),
                                 status="a_valider", meta=model_label(i["measurement"].get("model_version")))
                      for i in items]
            st.html(ui.who(first["patient_code"], f"Examen du {format_date(first['exam_date'])}") + ui.readouts(values))
            with st.container(horizontal=True, gap="small"):
                if st.button("Tout valider", key=f"valider_{exam_id}", icon=":material/done_all:",
                             help="Valide telles quelles les mesures proposées par l'IA pour cet examen."):
                    try:
                        api.validate_exam(patient_id, exam_id)
                    except ApiError as exc:
                        session.show_error(exc)
                    else:
                        session.flash(f"Mesures de {first['patient_code']} validées.")
                        st.rerun()
                open_file(patient_id, f"ouvrir_attente_{exam_id}")

with side:
    st.subheader("Alertes de croissance")
    if not alerts:
        st.html(ui.empty("Aucun poids fœtal hors de p10 à p90 au dernier examen.", "check_circle", positive=True))
    for alert in alerts:
        with st.container(border=True, key=f"fv-row-alert-{alert['patient_id']}"):
            st.html(ui.who(alert["patient_code"], f"Examen du {format_date(alert['exam_date'])}, EPF "
                           f"{grams(alert['efw_g'])}, {percentile(alert['efw_percentile'])}")
                    + ui.chips(ui.growth_chip(alert["growth"])))
            open_file(alert["patient_id"], f"ouvrir_alerte_{alert['patient_id']}")

    st.subheader("Échographies à programmer")
    if not due:
        st.html(ui.empty("Aucune échographie recommandée dans les deux semaines.", "event_available",
                         positive=True))
    for item in due:
        window = item["window"]
        state = "fenêtre ouverte" if window["status"] == "en_cours" else "fenêtre dans moins de 2 semaines"
        with st.container(border=True, key=f"fv-row-due-{item['patient_id']}"):
            st.html(ui.who(item["patient_code"], f"{window['label']}, {window['start_weeks']:.0f} à "
                           f"{window['end_weeks'] - 1:.0f} SA + 6 j ; aujourd'hui "
                           f"{item['ga_today_label'] or ga_label(None)}, {state}"))
            open_file(item["patient_id"], f"ouvrir_echo_{item['patient_id']}")

st.subheader("Raccourcis")
new, analyse, open_one = st.columns(3, gap="medium")
with new.container(border=True, height="stretch"):
    st.markdown("**:material/person_add: Nouvelle patiente**")
    st.caption("Code pseudonyme et date des dernières règles.")
    if st.button("Créer un dossier", key="accueil_nouvelle", width="stretch"):
        dialogs.open_dialog("nouvelle_patiente")
        st.rerun()
with analyse.container(border=True, height="stretch"):
    st.markdown("**:material/frame_inspect: Analyser une échographie**")
    st.caption("Plan reconnu, contour de la tête ou de l'abdomen, mesures en mm.")
    if st.button("Ouvrir l'analyse", key="accueil_analyse", type="primary", width="stretch"):
        st.switch_page(ANALYSE)
with open_one.container(border=True, height="stretch"):
    st.markdown("**:material/folder_shared: Ouvrir un dossier**")
    chosen = st.selectbox("Dossier", patients, index=None, format_func=lambda p: p["code"],
                          placeholder="Choisir une patiente…", label_visibility="collapsed", disabled=not patients)
    if st.button("Ouvrir le dossier", key="accueil_ouvrir", width="stretch", disabled=chosen is None):
        st.switch_page(DOSSIER, query_params={"id": str(chosen["id"])})

dialogs.show(api)
