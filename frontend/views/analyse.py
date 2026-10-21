"""Analyse d'une échographie par les modèles ONNX de l'API : plan, contour de la tête, biométrie."""
from __future__ import annotations

import base64
import hashlib
from datetime import date

import altair as alt
import pandas as pd
import streamlit as st

from fetovision_ui import session
from fetovision_ui.api import ApiError
from fetovision_ui.charts import TEAL
from fetovision_ui.format import DASH, MEASURE_LABELS, MEASURE_NAMES, mm, percent, plane_fr
from fetovision_ui.samples import sample_images

IMAGE_TYPES = ["png", "jpg", "jpeg", "bmp", "tif", "tiff", "dcm"]
UPLOAD, SAMPLE = "Téléverser", "Démonstration"

st.title("Analyser une échographie")
session.show_flash()
api = session.client()
samples = sample_images()

settings, display = st.columns([2, 3], gap="large")

with settings:
    source = st.segmented_control("Source", [UPLOAD, SAMPLE] if samples else [UPLOAD], default=UPLOAD,
                                  required=True, label_visibility="collapsed",
                                  help="Démonstration : images publiques de data/sample, hors entraînement.")
    filename, content, reference, default_px = None, None, None, None
    if source == SAMPLE:
        chosen = st.selectbox("Image", samples, format_func=lambda s: s.title)
        filename, content = chosen.path.name, chosen.path.read_bytes()
        reference, default_px = chosen, chosen.pixel_size_mm
        st.caption(f"Licence {chosen.license} · {chosen.source.split(':', 1)[-1]}")
    else:
        uploaded = st.file_uploader("Image", type=IMAGE_TYPES, help="PNG, JPG, BMP, TIFF ou DICOM "
                                    "(pour un DICOM, la taille du pixel est lue dans le fichier).")
        if uploaded is not None:
            filename, content = uploaded.name, uploaded.getvalue()
    key = hashlib.sha256(content).hexdigest()[:16] if content else "aucune"
    pixel_size = st.number_input("Taille d'un pixel (mm)", min_value=0.001, max_value=4.999, value=default_px,
                                 step=0.001, format="%.4f", placeholder="ex. 0,1200", key=f"px_{key}",
                                 help="Sans elle, les mesures restent en pixels. HC18 la fournit pour chaque image.")
    force_head = st.checkbox("Mesurer la tête quel que soit le plan",
                             help="Par défaut, la tête n'est mesurée que si le plan détecté est cérébral.")
    run = st.button("Analyser l'image", type="primary", icon=":material/image_search:", disabled=content is None,
                    width="stretch")

state = st.session_state.setdefault("analyse", {})
if run and content is not None:
    try:
        with st.spinner("Analyse en cours…"):
            state.update(key=key, result=api.analyze(filename, content, pixel_size, force_head), error=None)
    except ApiError as exc:
        state.update(key=key, result=None, error=exc)
same_image = state.get("key") == key
result = state.get("result") if same_image else None
error = state.get("error") if same_image else None

plane = result.get("plane") if result else None
head = result.get("head") if result else None

with display:
    if result and result.get("overlay_png_base64"):
        st.image(base64.b64decode(result["overlay_png_base64"]), caption="Contour de la tête détecté par le modèle",
                 width="stretch")
    elif content is not None and not filename.lower().endswith(".dcm"):
        st.image(content, caption=filename, width="stretch")
    elif content is None:
        st.info("Choisissez une image d'échographie : le plan détecté, le contour de la tête et les mesures "
                "s'afficheront ici.", icon=":material/image:")
    # mesures sous le contour dont elles sont tirées ; largeur ajustée au contenu : une mesure n'est jamais
    # tronquée, les cartes passent à la ligne sur un écran étroit
    if head:
        fmt = mm if head["unit"] == "mm" else (lambda v: f"{round(v)} px")
        with st.container(horizontal=True, gap="small"):
            for kind in ("hc", "bpd", "ofd"):
                st.metric(MEASURE_LABELS[kind], fmt(head[kind]), help=MEASURE_NAMES[kind], border=True,
                          width="content")
            st.metric("AG (PC)", head.get("ga_label") or DASH, help="Âge gestationnel d'après le PC (Hadlock)",
                      border=True, width="content")
        if reference is not None and reference.hc_mm and head["unit"] == "mm":
            gap = head["hc"] - reference.hc_mm
            st.caption(f"PC de référence HC18 : {mm(reference.hc_mm)} (écart du modèle : {mm(gap)}).")

# sous le bouton : erreurs, avertissements et plan reconnu
with settings:
    if error is not None:
        if error.status == 503:
            st.warning(error.message, icon=":material/info:")
            if st.button("Recharger les modèles", icon=":material/refresh:"):
                try:
                    loaded = api.reload_models()
                except ApiError as exc:
                    session.show_error(exc)
                else:
                    session.flash(f"Modèles chargés : {', '.join(loaded) or 'aucun'}.")
                    state.clear()
                    st.rerun()
        else:
            session.show_error(error)

    if result:
        for warning in result["warnings"]:
            st.warning(warning, icon=":material/warning:")
    if plane:
        with st.container(border=True):
            st.metric("Plan détecté", plane_fr(plane["label"]), help="Indice de confiance du modèle de plans",
                      delta=f"confiance {percent(plane['confidence'])}", delta_color="off", delta_arrow="off")
            table = pd.DataFrame([{"plan": plane_fr(label), "probabilité": p}
                                  for label, p in plane["probabilities"].items()])
            st.altair_chart(alt.Chart(table).mark_bar(color=TEAL).encode(
                x=alt.X("probabilité:Q", title=None, axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 1])),
                y=alt.Y("plan:N", sort="-x", title=None, axis=alt.Axis(labelOverlap=False, labelLimit=160)),
                tooltip=["plan", alt.Tooltip("probabilité:Q", format=".0%")]).properties(height=alt.Step(26)),
                width="stretch")

if head and head["unit"] == "mm":
    st.subheader("Ajouter ces mesures au suivi d'une patiente")
    try:
        patients = api.list_patients()
    except ApiError as exc:
        session.show_error(exc)
        st.stop()
    # patiente déjà choisie quand on arrive depuis son dossier (?patiente=id)
    preselected = st.query_params.get("patiente", "")
    index = next((i for i, p in enumerate(patients) if str(p["id"]) == preselected), None)
    with st.form("enregistrer_mesures"):
        left, right = st.columns(2)
        patient = left.selectbox("Patiente", patients, index=index, format_func=lambda p: p["code"],
                                 placeholder="Choisir…")
        exam_date = right.date_input("Date de l'examen", value=date.today(), format="DD/MM/YYYY",
                                     max_value=date.today())
        st.caption("Les mesures sont enregistrées comme proposées par l'IA : elles restent à valider par le médecin.")
        if st.form_submit_button("Ajouter à son suivi", type="primary", icon=":material/save:"):
            if patient is None:
                st.error("Choisissez une patiente.")
            else:
                measurements = [{"kind": kind, "value_mm": round(head[kind], 1), "source": "ia",
                                 "model_version": head.get("model_version")} for kind in ("hc", "bpd", "ofd")]
                try:
                    api.create_exam(patient["id"], exam_date, measurements,
                                    "Mesures céphaliques proposées par FetoVision (IA), à valider.")
                except ApiError as exc:
                    session.show_error(exc)
                else:
                    session.flash("Mesures ajoutées au suivi.")
                    st.switch_page("views/dossier.py", query_params={"id": str(patient["id"])})
