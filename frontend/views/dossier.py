"""Dossier d'une patiente : frise de la grossesse, courbe de croissance, examens et validation des
mesures proposées par l'IA (valider, corriger, rejeter), comptes rendus PDF."""
from __future__ import annotations

import streamlit as st

from fetovision_ui import charts, dialogs, session, theme, ui
from fetovision_ui.api import ApiError
from fetovision_ui.format import (DASH, MEASURE_KINDS, MEASURE_LABELS, MEASURE_NAMES, TRIMESTERS, decimal,
                                  exam_ga_label, format_date, grams, mm, model_label, percentile)

PATIENTES, ANALYSE = "views/patientes.py", "views/analyse.py"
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
        st.info("Aucune patiente : créez d'abord un dossier.", icon=":material/info:")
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
    exams = sorted(api.list_exams(patient_id), key=lambda e: (e["exam_date"], e["id"]), reverse=True)
    growth = api.growth(patient_id)
    timeline = api.timeline(patient_id)
except ApiError as exc:
    if exc.status == 404:
        st.query_params.clear()
        session.flash("Ce dossier n'existe plus.", kind="warning")
        st.switch_page(PATIENTES)
    session.show_error(exc)
    st.stop()

admin = session.is_admin()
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


def call(action, success: str) -> None:
    """Appelle l'API, puis recharge la page avec un message (ou affiche l'erreur)."""
    try:
        action()
    except ApiError as exc:
        session.show_error(exc)
    else:
        session.flash(success)
        st.rerun()


# --- En-tête -----------------------------------------------------------------------------------
head, actions = st.columns([2, 3], vertical_alignment="center")
head.title(patient["code"])
with actions.container(horizontal=True, horizontal_alignment="right"):
    if st.button("Analyser une échographie", type="primary", icon=":material/frame_inspect:",
                 help="Les mesures proposées par l'IA pourront être ajoutées à ce dossier."):
        st.switch_page(ANALYSE, query_params={"patiente": str(patient_id)})
    if st.button("Nouvel examen", icon=":material/add_circle:"):
        dialogs.open_dialog("nouvel_examen", patient=patient)
        st.rerun()
    if st.button("Modifier le dossier", icon=":material/edit:"):
        dialogs.open_dialog("modifier_dossier", patient=patient)
        st.rerun()
session.show_flash()

facts = [ui.chip(f"Terme {patient['ga_today_label']}" if patient["ga_today_label"] else "Terme inconnu (DDR)",
                 "accent", "pregnancy"),
         ui.chip(TRIMESTERS.get(patient.get("trimester"), "Trimestre inconnu"), None, "timelapse"),
         ui.chip(f"DDR {format_date(patient['lmp_date'])}", None, "calendar_month")]
if patient["pending_reviews"]:
    facts.append(ui.chip(f"{patient['pending_reviews']} mesure(s) de l'IA à valider", "wait", "pending_actions"))
facts.append(ui.growth_chip(patient.get("growth")))
st.html(ui.chips(*facts))
if patient.get("notes"):
    st.caption(patient["notes"])

st.html(ui.timeline(timeline))

# --- Croissance et dernier examen ---------------------------------------------------------------
chart_col, last_col = st.columns([3, 2], gap="large")
with chart_col:
    st.subheader("Croissance")
    st.plotly_chart(charts.growth_figure(growth, theme.colors()), theme="streamlit", config=charts.CONFIG,
                    key="courbe_croissance")
    caption = ("Poids fœtal estimé (Hadlock) sur les percentiles de Hadlock 1991. Point creux : mesures de l'IA "
               "encore à valider.")
    if not any(p.get("efw_g") for p in growth["points"]):
        caption += " Ajoutez un examen avec PA et LF pour placer un premier point."
    st.caption(caption)
with last_col:
    st.subheader("Dernière estimation")
    latest = next((e for e in exams if e["assessment"].get("efw_g") is not None), None)
    if latest is None:
        st.html(ui.empty("Pas encore de poids fœtal : il faut le PA et la LF d'un même examen.", "scale"))
    else:
        a = latest["assessment"]
        st.html(ui.readouts([
            ui.readout("EPF", decimal(a["efw_g"], 0), "g", meta=a.get("efw_formula")),
            ui.readout("Percentile", percentile(a.get("efw_percentile")), "", meta="Hadlock 1991"),
            ui.readout("AG biométrique", a.get("ga_biometry_label") or DASH, "", meta="moyenne des mesures"),
        ]) + ui.chips(ui.growth_chip(a["growth"]),
                      ui.chip("Synthèse provisoire", "wait", "pending") if latest["provisional"] else ""))
        st.caption(f"Examen du {format_date(latest['exam_date'])} : {a['growth']['label']}.")


# --- Examens -----------------------------------------------------------------------------------
def measurement_card(exam: dict, m: dict) -> None:
    """Lecture d'étrier d'une mesure et décisions possibles du médecin."""
    meta = f"IA, {model_label(m.get('model_version'))}" if m["source"] == "ia" else "saisie manuelle"
    was = mm(m["ai_value_mm"]) if m["status"] == "corrigee" and m.get("ai_value_mm") is not None else None
    if m.get("reviewed_by"):
        reviewer = "sur le poste local" if m["reviewed_by"] == "poste-local" else f"par {m['reviewed_by']}"
        meta = f"revue {reviewer}" if was else f"{'IA' if m['source'] == 'ia' else 'manuelle'}, revue {reviewer}"
    st.html(ui.readout(MEASURE_LABELS[m["kind"]], decimal(m["value_mm"]), status=m["status"], show_status=True,
                       meta=meta, was=was, title=MEASURE_NAMES[m["kind"]]))
    url = (patient_id, exam["id"], m["id"])
    name = MEASURE_LABELS[m["kind"]]
    # décisions en icônes (le libellé reste lu par les lecteurs d'écran), à côté de l'état de la mesure
    with st.container(horizontal=True, gap="small", vertical_alignment="center", key=f"fv-acts-{m['id']}"):
        if m["status"] == "a_valider" and st.button("Valider", key=f"valider_{m['id']}", icon=":material/check:",
                                                    type="tertiary", help=f"Valider le {name} proposé par l'IA"):
            call(lambda: api.review(*url, "valider"), f"{name} validé.")
        if m["status"] != "rejetee" and st.button("Corriger", key=f"corriger_{m['id']}", icon=":material/edit:",
                                                  type="tertiary", help=f"Corriger la valeur du {name}"):
            dialogs.open_dialog("corriger", patient=patient, exam=exam, measurement=m)
            st.rerun()
        if m["status"] != "rejetee" and m["source"] == "ia" and st.button(
                "Rejeter", key=f"rejeter_{m['id']}", icon=":material/block:", type="tertiary",
                help=f"Rejeter le {name} : il ne compte plus dans l'EPF ni dans la courbe"):
            call(lambda: api.review(*url, "rejeter"), f"{name} rejeté : il ne compte plus.")
        if m["status"] == "rejetee" and st.button("Rétablir", key=f"retablir_{m['id']}", icon=":material/undo:",
                                                  type="tertiary", help=f"Reprendre le {name} dans les calculs"):
            call(lambda: api.review(*url, "valider"), f"{name} rétabli.")


st.subheader("Examens")
if not exams:
    st.html(ui.empty("Aucun examen. Saisissez des mesures avec « Nouvel examen » ou analysez une échographie.",
                     "ecg"))
for exam in exams:
    a = exam["assessment"]
    with st.container(border=True, key=f"fv-exam-{exam['id']}"):
        title_col, actions_col = st.columns([2, 3], vertical_alignment="center")
        title_col.html(ui.who(f"Examen du {format_date(exam['exam_date'])}", exam_ga_label(exam), large=True))
        with actions_col.container(horizontal=True, horizontal_alignment="right", vertical_alignment="center"):
            if exam["pending_reviews"] and st.button("Tout valider", key=f"tout_{exam['id']}",
                                                     icon=":material/done_all:"):
                call(lambda e=exam: api.validate_exam(patient_id, e["id"]), "Mesures de l'examen validées.")
            st.download_button(
                "Compte rendu PDF", data=lambda e=exam: api.report_pdf(patient_id, e["id"]),
                file_name=f"fetovision_{patient['code']}_examen_{exam['id']}.pdf", mime="application/pdf",
                icon=":material/picture_as_pdf:", key=f"pdf_{exam['id']}", on_click="ignore")
            if st.button("Modifier", key=f"modifier_{exam['id']}", type="tertiary", icon=":material/edit_calendar:"):
                dialogs.open_dialog("modifier_examen", patient=patient, exam=exam)
                st.rerun()
            if admin and st.button("Supprimer", key=f"suppr_{exam['id']}", type="tertiary", icon=":material/delete:"):
                ask_confirmation("examen", exam["id"])
        if confirmation("examen", exam["id"], f"Supprimer l'examen du {format_date(exam['exam_date'])} ?",
                        "Supprimer l'examen"):
            call(lambda e=exam: api.delete_exam(patient_id, e["id"]), "Examen supprimé.")
        ordered = sorted(exam["measurements"], key=lambda m: (MEASURE_KINDS.index(m["kind"]), m["id"]))
        if exam["pending_reviews"]:
            st.html(ui.hint("Pour chaque mesure de l'IA :", [("check", "valider"), ("edit", "corriger"),
                                                             ("block", "rejeter")]))
        if ordered:
            for column, m in zip(st.columns(max(4, len(ordered)), gap="small"), ordered):
                with column:
                    measurement_card(exam, m)
        else:
            st.caption("Aucune mesure dans cet examen.")
        weight = (f"EPF {grams(a['efw_g'])}, {percentile(a.get('efw_percentile'))}" if a.get("efw_g") is not None
                  else "EPF non calculé (PA et LF nécessaires)")
        st.html(ui.chips(ui.chip(weight, None, "scale"), ui.growth_chip(a["growth"]),
                         ui.chip("Synthèse provisoire : mesures de l'IA à valider", "wait", "pending")
                         if exam["provisional"] else ""))
        if exam.get("notes"):
            st.caption(exam["notes"])

# --- Suppression du dossier (administrateurs) ---------------------------------------------------
# en bas de page et repliée : une action définitive ne doit pas être à portée de clic
if admin:
    with st.expander("Supprimer le dossier", icon=":material/delete:"):
        st.caption(f"Supprime définitivement {patient['code']} et ses {len(exams)} examen(s). L'action est "
                   "tracée dans le journal d'audit.")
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

dialogs.show(api)
