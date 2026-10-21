"""Dossier d'une patiente : terme, courbe de croissance, examens, comptes rendus PDF."""
from __future__ import annotations

from datetime import date

import streamlit as st

from fetovision_ui import session
from fetovision_ui.api import ApiError
from fetovision_ui.charts import growth_chart
from fetovision_ui.format import (DASH, EXAM_FORM_KINDS, MEASURE_LABELS, MEASURE_NAMES, exam_ga_label,
                                  format_date, grams, measurement_value, parse_date, parse_mm, percentile)

PATIENTES = "views/patientes.py"
ANALYSE = "views/analyse.py"
api = session.client()


def choose_patient() -> None:
    """Sans patiente dans l'adresse (?id=…) : choix dans la liste."""
    st.title("Dossier patiente")
    try:
        patients = api.list_patients()
    except ApiError as exc:
        session.show_error(exc)
        st.stop()
    if not patients:
        st.info("Aucune patiente : créez d'abord un dossier.")
        st.page_link(PATIENTES, label="Créer un dossier", icon=":material/person_add:")
        st.stop()
    chosen = st.selectbox("Patiente", patients, index=None, format_func=lambda p: p["code"],
                          placeholder="Choisir une patiente…")
    if chosen:
        st.query_params["id"] = str(chosen["id"])
        st.rerun()
    st.stop()


raw_id = st.query_params.get("id", "")
if not raw_id.isdigit():
    choose_patient()
patient_id = int(raw_id)

try:
    patient = api.get_patient(patient_id)
    exams = sorted(api.list_exams(patient_id), key=lambda e: e["exam_date"], reverse=True)
    growth = api.growth(patient_id)
except ApiError as exc:
    if exc.status == 404:
        st.query_params.clear()
        session.flash("Ce dossier n'existe plus.", kind="warning")
        st.switch_page(PATIENTES)
    session.show_error(exc)
    st.stop()


CONFIRM = "confirmer_suppression"  # suppression en attente de confirmation : ("patiente" | "examen", id)


def ask_confirmation(kind: str, item_id: int) -> None:
    st.session_state[CONFIRM] = (kind, item_id)


def confirmation(kind: str, item_id: int, question: str, label: str) -> bool:
    """Affiche la demande de confirmation en attente ; True si l'utilisateur confirme."""
    if st.session_state.get(CONFIRM) != (kind, item_id):
        return False
    st.warning(question, icon=":material/warning:")
    with st.container(horizontal=True):
        confirmed = st.button(label, key=f"confirmer_{kind}_{item_id}", type="primary", icon=":material/delete:")
        cancelled = st.button("Annuler", key=f"annuler_{kind}_{item_id}")
    if cancelled:
        st.session_state.pop(CONFIRM, None)
        st.rerun()
    if confirmed:
        st.session_state.pop(CONFIRM, None)
    return confirmed


def growth_color(growth_status: dict) -> str:
    return "red" if growth_status["alert"] else "green" if growth_status["code"] == "normal" else "gray"


title, action = st.columns([3, 2], vertical_alignment="center")
title.title(patient["code"])
with action.container(horizontal=True, horizontal_alignment="right"):
    if st.button("Analyser une échographie", icon=":material/image_search:",
                 help="Les mesures proposées par l'IA pourront être ajoutées à ce dossier."):
        st.switch_page(ANALYSE, query_params={"patiente": str(patient_id)})
session.show_flash()

# --- Synthèse -----------------------------------------------------------------------------
latest = exams[0]["assessment"] if exams else None
with st.container(horizontal=True, gap="medium"):
    st.metric("Terme aujourd'hui", patient["ga_today_label"] or DASH, border=True,
              help="D'après la date des dernières règles")
    st.metric("Dernières règles", format_date(patient["lmp_date"]), border=True)
    if latest and latest.get("efw_g") is not None:
        st.metric("Dernier EPF", grams(latest["efw_g"]), delta=percentile(latest.get("efw_percentile")),
                  delta_color=growth_color(latest["growth"]), delta_arrow="off", border=True,
                  delta_description=f"examen du {format_date(exams[0]['exam_date'])}",
                  help=latest["growth"]["label"])
    else:
        st.metric("Dernier EPF", DASH, border=True, help="PA et LF nécessaires pour estimer le poids fœtal")
    st.metric("Examens", len(exams), border=True)

# --- Croissance ---------------------------------------------------------------------------
st.subheader("Croissance")
st.altair_chart(growth_chart(growth), width="stretch")
caption = ("Poids fœtal estimé (Hadlock) sur les percentiles de référence de Hadlock 1991 : bande p10 à p90, "
           "trait plein pour la médiane, tirets pour p3 et p97.")
if not any(p.get("efw_g") for p in growth["points"]):
    caption += " Ajoutez un examen avec PA et LF pour placer un premier point."
st.caption(caption)

# --- Examens ------------------------------------------------------------------------------
st.subheader("Examens")
with st.expander("Nouvel examen", expanded=not exams, icon=":material/add_circle:"):
    with st.form("nouvel_examen", clear_on_submit=True, border=False):
        st.caption("Mesures en millimètres. Le PA et la LF sont nécessaires pour estimer le poids fœtal.")
        columns = st.columns(len(EXAM_FORM_KINDS) + 1)
        lmp_date = parse_date(patient["lmp_date"])
        exam_date = columns[0].date_input("Date de l'examen", value=date.today(), format="DD/MM/YYYY",
                                          min_value=lmp_date if lmp_date and lmp_date <= date.today() else None,
                                          max_value=date.today())
        typed = {kind: column.text_input(f"{MEASURE_LABELS[kind]} (mm)", placeholder=DASH,
                                         help=MEASURE_NAMES[kind], key=f"mesure_{kind}")
                 for column, kind in zip(columns[1:], EXAM_FORM_KINDS)}
        notes = st.text_area("Notes", height=80)
        if st.form_submit_button("Enregistrer l'examen", type="primary", icon=":material/save:"):
            measurements, errors = [], []
            for kind, text in typed.items():
                try:
                    value = parse_mm(text)
                except ValueError:
                    errors.append(f"{MEASURE_LABELS[kind]} : « {text} » n'est pas une mesure en mm valide.")
                    continue
                if value is not None:
                    measurements.append({"kind": kind, "value_mm": value})
            if errors:
                for error in errors:
                    st.error(error)
            else:
                try:
                    api.create_exam(patient_id, exam_date, measurements, notes)
                except ApiError as exc:
                    session.show_error(exc)
                else:
                    session.flash("Examen enregistré.")
                    st.rerun()

if not exams:
    st.info("Aucun examen. Saisissez les mesures ci-dessus ou importez-les depuis l'analyse d'une échographie.")
for exam in exams:
    a = exam["assessment"]
    with st.container(border=True):
        head, actions = st.columns([3, 2], vertical_alignment="center")
        head.markdown(f"**Examen du {format_date(exam['exam_date'])}** · {exam_ga_label(exam)}")
        with actions.container(horizontal=True, horizontal_alignment="right", vertical_alignment="center"):
            st.download_button(
                "Compte rendu PDF", data=lambda e=exam: api.report_pdf(patient_id, e["id"]),
                file_name=f"fetovision_{patient['code']}_examen_{exam['id']}.pdf", mime="application/pdf",
                icon=":material/picture_as_pdf:", key=f"pdf_{exam['id']}", on_click="ignore")
            if st.button("Supprimer", key=f"suppr_{exam['id']}", type="tertiary", icon=":material/delete:"):
                ask_confirmation("examen", exam["id"])
        if confirmation("examen", exam["id"], f"Supprimer l'examen du {format_date(exam['exam_date'])} ?",
                        "Supprimer l'examen"):
            try:
                api.delete_exam(patient_id, exam["id"])
            except ApiError as exc:
                session.show_error(exc)
            else:
                session.flash("Examen supprimé.")
                st.rerun()
        measures = [f"{MEASURE_LABELS[kind]} **{measurement_value(exam, kind)}**" for kind in EXAM_FORM_KINDS]
        weight = f"EPF **{grams(a['efw_g'])}**"
        if a.get("efw_percentile") is not None:
            weight += f" ({percentile(a['efw_percentile'])})"
        st.markdown(" · ".join([*measures, weight]))
        st.badge(a["growth"]["label"], color=growth_color(a["growth"]),
                 icon=":material/warning:" if a["growth"]["alert"] else None,
                 help=a.get("efw_formula") or "PA et LF nécessaires pour estimer le poids fœtal")
        if exam.get("notes"):
            st.caption(exam["notes"])

# --- Suppression du dossier ---------------------------------------------------------------
# en bas de page et repliée : une action définitive ne doit pas être à portée de clic
with st.expander("Supprimer le dossier", icon=":material/delete:"):
    st.caption(f"Supprime définitivement {patient['code']} et ses {len(exams)} examen(s).")
    if st.button("Supprimer la patiente", icon=":material/delete:"):
        ask_confirmation("patiente", patient_id)
    if confirmation("patiente", patient_id, f"Supprimer définitivement le dossier {patient['code']} et ses "
                    f"{len(exams)} examen(s) ?", "Supprimer définitivement"):
        try:
            api.delete_patient(patient_id)
        except ApiError as exc:
            session.show_error(exc)
        else:
            st.query_params.clear()
            session.flash(f"Dossier {patient['code']} supprimé.")
            st.switch_page(PATIENTES)
