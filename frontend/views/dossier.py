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
    exams = api.list_exams(patient_id)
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
    yes, no, _ = st.columns([1.4, 1, 3])
    if no.button("Annuler", key=f"annuler_{kind}_{item_id}"):
        st.session_state.pop(CONFIRM, None)
        st.rerun()
    if yes.button(label, key=f"confirmer_{kind}_{item_id}", type="primary", icon=":material/delete:"):
        st.session_state.pop(CONFIRM, None)
        return True
    return False


title, action = st.columns([4, 1], vertical_alignment="bottom")
title.title(patient["code"])
if action.button("Supprimer la patiente", icon=":material/delete:"):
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
session.show_flash()

lmp, today, count = st.columns(3)
lmp.metric("Dernières règles", format_date(patient["lmp_date"]))
today.metric("Terme aujourd'hui", patient["ga_today_label"] or DASH)
count.metric("Examens", len(exams))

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
if not exams:
    st.info("Aucun examen. Saisissez les mesures ci-dessous ou importez-les depuis l'analyse d'une échographie.")
for exam in sorted(exams, key=lambda e: e["exam_date"], reverse=True):
    a = exam["assessment"]
    growth_label = a["growth"]["label"]
    with st.container(border=True):
        head, report, delete = st.columns([5, 2, 1], vertical_alignment="center")
        head.markdown(f"**Examen du {format_date(exam['exam_date'])}** · {exam_ga_label(exam)}")
        report.download_button(
            "Compte rendu PDF", data=lambda e=exam: api.report_pdf(patient_id, e["id"]),
            file_name=f"fetovision_{patient['code']}_examen_{exam['id']}.pdf", mime="application/pdf",
            icon=":material/picture_as_pdf:", key=f"pdf_{exam['id']}", on_click="ignore")
        if delete.button("Supprimer", key=f"suppr_{exam['id']}", type="tertiary", icon=":material/delete:"):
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
        code = a["growth"]["code"]
        st.badge(growth_label, color="red" if a["growth"]["alert"] else "green" if code == "normal" else "gray",
                 icon=":material/warning:" if a["growth"]["alert"] else None,
                 help=a.get("efw_formula") or "PA et LF nécessaires pour estimer le poids fœtal")
        if exam.get("notes"):
            st.caption(exam["notes"])

# --- Nouvel examen ------------------------------------------------------------------------
st.subheader("Nouvel examen")
with st.form("nouvel_examen", clear_on_submit=True):
    st.caption("Mesures en millimètres. Le PA et la LF sont nécessaires pour estimer le poids fœtal.")
    columns = st.columns(len(EXAM_FORM_KINDS) + 1)
    lmp_date = parse_date(patient["lmp_date"])
    exam_date = columns[0].date_input("Date de l'examen", value=date.today(), format="DD/MM/YYYY",
                                      min_value=lmp_date if lmp_date and lmp_date <= date.today() else None,
                                      max_value=date.today())
    typed = {kind: column.text_input(f"{MEASURE_LABELS[kind]} (mm)", placeholder=DASH, help=MEASURE_NAMES[kind],
                                     key=f"mesure_{kind}")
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
