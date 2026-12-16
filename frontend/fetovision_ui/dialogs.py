"""Fenêtres de saisie (st.dialog) : nouvelle patiente, modification d'un dossier ou d'un examen,
nouvel examen, correction d'une mesure.

La fenêtre ouverte est notée dans la session : elle reste affichée tant que la saisie n'est pas
enregistrée ou fermée (croix, Échap), ce qui garde aussi les tests (AppTest) simples.
"""
from __future__ import annotations

from datetime import date

import streamlit as st

from . import session
from .api import ApiClient, ApiError
from .format import DASH, EXAM_FORM_KINDS, MEASURE_LABELS, MEASURE_NAMES, mm, parse_date, parse_mm

KEY = "fv_dialog"
DOSSIER = "views/dossier.py"


def open_dialog(name: str, **context) -> None:
    st.session_state[KEY] = (name, context)


def close() -> None:
    st.session_state.pop(KEY, None)


def _code_error(code: str) -> str | None:
    return "Le code patiente est obligatoire." if not code or not code.strip() else None


@st.dialog("Nouvelle patiente", on_dismiss=close)
def _new_patient(api: ApiClient) -> None:
    st.caption("Un dossier par grossesse, identifié par un code pseudonyme : jamais de nom ni de numéro de CIN.")
    with st.form("nouvelle_patiente", border=False):
        code = st.text_input("Code patiente", max_chars=64, placeholder="P-0001")
        lmp = st.date_input("Date des dernières règles (DDR)", value=None, format="DD/MM/YYYY",
                            max_value=date.today(), help="Référence du terme et des échographies recommandées.")
        notes = st.text_area("Notes", height=80, max_chars=2000, placeholder="Gestité, parité, antécédents utiles…")
        submitted = st.form_submit_button("Créer le dossier", type="primary", icon=":material/person_add:")
    if submitted:
        if error := _code_error(code):
            st.error(error)
            return
        try:
            patient = api.create_patient(code, lmp, notes)
        except ApiError as exc:
            st.error(exc.message, icon=":material/error:")
            return
        close()
        session.flash(f"Dossier {patient['code']} créé.")
        st.switch_page(DOSSIER, query_params={"id": str(patient["id"])})


@st.dialog("Modifier le dossier", on_dismiss=close)
def _edit_patient(api: ApiClient, patient: dict) -> None:
    with st.form("modifier_dossier", border=False):
        code = st.text_input("Code patiente", value=patient["code"], max_chars=64)
        lmp = st.date_input("Date des dernières règles (DDR)", value=parse_date(patient["lmp_date"]),
                            format="DD/MM/YYYY", max_value=date.today())
        notes = st.text_area("Notes", value=patient.get("notes") or "", height=100, max_chars=2000)
        submitted = st.form_submit_button("Enregistrer les modifications", type="primary", icon=":material/save:")
    if submitted:
        if error := _code_error(code):
            st.error(error)
            return
        try:
            api.update_patient(patient["id"], code, lmp, notes, patient.get("birth_year"))
        except ApiError as exc:
            st.error(exc.message, icon=":material/error:")
            return
        close()
        session.flash("Dossier modifié.")
        st.rerun()


def _measurements(typed: dict[str, str]) -> tuple[list[dict], list[str]]:
    measurements, errors = [], []
    for kind, text in typed.items():
        try:
            value = parse_mm(text)
        except ValueError:
            errors.append(f"{MEASURE_LABELS[kind]} : « {text} » n'est pas une mesure en mm valide.")
            continue
        if value is not None:
            measurements.append({"kind": kind, "value_mm": value})
    return measurements, errors


@st.dialog("Nouvel examen", width="large", on_dismiss=close)
def _new_exam(api: ApiClient, patient: dict) -> None:
    st.caption("Mesures en millimètres, saisies par le médecin (validées d'emblée). Le PA et la LF sont "
               "nécessaires pour estimer le poids fœtal.")
    lmp = parse_date(patient["lmp_date"])
    with st.form("nouvel_examen", border=False):
        exam_date = st.date_input("Date de l'examen", value=date.today(), format="DD/MM/YYYY",
                                  min_value=lmp if lmp and lmp <= date.today() else None, max_value=date.today())
        columns = st.columns(len(EXAM_FORM_KINDS))
        typed = {kind: column.text_input(f"{MEASURE_LABELS[kind]} (mm)", placeholder=DASH, help=MEASURE_NAMES[kind],
                                         key=f"mesure_{kind}")
                 for column, kind in zip(columns, EXAM_FORM_KINDS)}
        notes = st.text_area("Notes", height=80, max_chars=2000)
        submitted = st.form_submit_button("Enregistrer l'examen", type="primary", icon=":material/save:")
    if submitted:
        measurements, errors = _measurements(typed)
        for error in errors:
            st.error(error)
        if errors:
            return
        try:
            api.create_exam(patient["id"], exam_date, measurements, notes)
        except ApiError as exc:
            st.error(exc.message, icon=":material/error:")
            return
        close()
        session.flash("Examen enregistré.")
        st.rerun()


@st.dialog("Modifier l'examen", on_dismiss=close)
def _edit_exam(api: ApiClient, patient: dict, exam: dict) -> None:
    with st.form("modifier_examen", border=False):
        exam_date = st.date_input("Date de l'examen", value=parse_date(exam["exam_date"]), format="DD/MM/YYYY",
                                  max_value=date.today())
        notes = st.text_area("Notes", value=exam.get("notes") or "", height=100, max_chars=2000)
        submitted = st.form_submit_button("Enregistrer les modifications", type="primary", icon=":material/save:")
    if submitted:
        try:
            api.update_exam(patient["id"], exam["id"], exam_date, notes)
        except ApiError as exc:
            st.error(exc.message, icon=":material/error:")
            return
        close()
        session.flash("Examen modifié.")
        st.rerun()


@st.dialog("Corriger la mesure", on_dismiss=close)
def _correct(api: ApiClient, patient: dict, exam: dict, measurement: dict) -> None:
    kind = measurement["kind"]
    proposed = measurement.get("ai_value_mm") or measurement["value_mm"]
    st.caption(f"{MEASURE_NAMES[kind]} proposé par l'IA : {mm(proposed)}. La valeur de l'IA reste conservée "
               "pour mesurer son écart.")
    with st.form("corriger_mesure", border=False):
        typed = st.text_input(f"{MEASURE_LABELS[kind]} corrigé (mm)", value=f"{measurement['value_mm']:.1f}"
                              .replace(".", ","))
        note = st.text_input("Motif (facultatif)", max_chars=300, placeholder="Ex. étriers mal placés sur l'os")
        submitted = st.form_submit_button("Enregistrer la correction", type="primary", icon=":material/edit:")
    if submitted:
        try:
            value = parse_mm(typed)
        except ValueError:
            st.error(f"« {typed} » n'est pas une mesure en mm valide.")
            return
        if value is None:
            st.error("Indiquez la valeur corrigée.")
            return
        try:
            api.review(patient["id"], exam["id"], measurement["id"], "corriger", value, note)
        except ApiError as exc:
            st.error(exc.message, icon=":material/error:")
            return
        close()
        session.flash(f"{MEASURE_LABELS[kind]} corrigé : {mm(value)}.")
        st.rerun()


DIALOGS = {"nouvelle_patiente": _new_patient, "modifier_dossier": _edit_patient, "nouvel_examen": _new_exam,
           "modifier_examen": _edit_exam, "corriger": _correct}


def show(api: ApiClient) -> None:
    """Affiche la fenêtre ouverte, s'il y en a une (à appeler en fin de page)."""
    current = st.session_state.get(KEY)
    if current and current[0] in DIALOGS:
        DIALOGS[current[0]](api, **current[1])
