"""Analyse d'une échographie par les modèles ONNX de l'API : plan, tête (+ structures), abdomen.

L'écran reprend la console d'un échographe : l'image sur fond noir avec son échelle, la ligne
d'information (plan, confiance, temps de calcul) et les mesures en lectures d'étrier. Les mesures
ajoutées au suivi restent « à valider » jusqu'à la décision du médecin, dans le dossier.
"""
from __future__ import annotations

import base64
import hashlib
from datetime import date

import streamlit as st

from fetovision_ui import charts, session, theme, ui
from fetovision_ui.api import ApiError
from fetovision_ui.format import (MEASURE_LABELS, MEASURE_NAMES, TARGET_HELP, TARGETS, decimal, mm, mm2, percent,
                                  plane_fr)
from fetovision_ui.samples import sample_images

IMAGE_TYPES = ["png", "jpg", "jpeg", "bmp", "tif", "tiff", "dcm"]
UPLOAD, SAMPLE = "Téléverser", "Démonstration"
LAYERS = {"ensemble": "Contour + structures", "contour": "Contour", "structures": "Structures"}
QUALITY = {"optimale": ("Coupe optimale", "ok", "check_circle"),
           "sous-optimale": ("Coupe sous-optimale", "wait", "warning")}
PLURAL = {"ventricules"}  # accord : « Ventricules latéraux : visibles »
STAGE_NAMES = {"decode": "image", "planes": "plan", "segmentation": "contours", "render": "dessin"}

st.title("Analyser une échographie")
st.caption("Le plan est reconnu automatiquement ; choisissez ce qu'il faut mesurer, puis vérifiez le contour "
           "proposé avant d'ajouter les mesures au suivi.")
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
        st.caption(f"Licence {chosen.license}, {chosen.source.split(':', 1)[-1]}")
    else:
        uploaded = st.file_uploader("Image", type=IMAGE_TYPES, help="PNG, JPG, BMP, TIFF ou DICOM "
                                    "(pour un DICOM, la taille du pixel est lue dans le fichier).")
        if uploaded is not None:
            filename, content = uploaded.name, uploaded.getvalue()
    key = hashlib.sha256(content).hexdigest()[:16] if content else "aucune"
    target = st.segmented_control("Mesurer", list(TARGETS), default="auto", required=True,
                                  format_func=TARGETS.get, key="cible",
                                  help=" ".join(f"{TARGETS[k]} : {v}" for k, v in TARGET_HELP.items()))
    st.caption(TARGET_HELP[target])
    pixel_size = st.number_input("Taille d'un pixel (mm)", min_value=0.001, max_value=4.999, value=default_px,
                                 step=0.001, format="%.4f", placeholder="ex. 0,1200", key=f"px_{key}",
                                 help="Sans elle, les mesures restent en pixels. HC18 la fournit pour chaque image ; "
                                      "un fichier DICOM la contient.")
    run = st.button("Analyser l'image", type="primary", icon=":material/frame_inspect:", disabled=content is None,
                    width="stretch")

state = st.session_state.setdefault("analyse", {})
if run and content is not None:
    try:
        with st.spinner("Analyse en cours…"):
            state.update(key=key, target=target, error=None,
                         result=api.analyze(filename, content, pixel_size, target=target))
    except ApiError as exc:
        state.update(key=key, target=target, result=None, error=exc)
same_image = state.get("key") == key and state.get("target") == target
result = state.get("result") if same_image else None
error = state.get("error") if same_image else None

plane = result.get("plane") if result else None
head = result.get("head") if result else None
abdomen = result.get("abdomen") if result else None
structures = (result.get("structures") or {}).get("items") if result else None
overlays = (result.get("overlays") or {}) if result else {}
timings = (result.get("timings_ms") or {}) if result else {}


def hud_items() -> list[tuple[str, str]]:
    items = []
    if plane:
        items.append(("Plan", f"{plane_fr(plane['label'])} {percent(plane['confidence'])}"))
    if result and result.get("target"):
        items.append(("Mesure", TARGETS.get(result["target"], result["target"])))
    if result and result.get("pixel_size_mm"):
        items.append(("Pixel", f"{result['pixel_size_mm']:.4f} mm".replace(".", ",")))
    if timings.get("total") is not None:
        items.append(("Calcul", f"{timings['total']:.0f} ms"))
    return items


with display:
    with st.container(key="fv-screen"):
        if result:
            st.html(ui.hud(hud_items(), live="Image figée"))
        else:
            st.html(ui.hud([("Source", filename or "aucune image")], live="En attente"))
        if overlays:
            available = [k for k in LAYERS if k in overlays]
            layer = available[0]
            if len(available) > 1:
                layer = st.segmented_control("Affichage", available, default=available[0], required=True,
                                             format_func=LAYERS.get, key="calque", label_visibility="collapsed")
            st.image(base64.b64decode(overlays[layer]), width="stretch",
                     caption="Contours proposés par les modèles : à vérifier avant toute utilisation")
            st.html(ui.legend(result.get("legend", [])))
        elif result and result.get("overlay_png_base64"):
            st.image(base64.b64decode(result["overlay_png_base64"]), caption="Contour détecté par le modèle",
                     width="stretch")
        elif content is not None and not filename.lower().endswith(".dcm"):
            st.image(content, caption=filename, width="stretch")
        elif content is None:
            st.html(ui.screen_placeholder("Choisissez une image d'échographie : le plan reconnu, le contour et les "
                                          "mesures s'afficheront ici."))
        else:
            st.html(ui.screen_placeholder(f"{filename} : fichier DICOM prêt, lancez l'analyse pour l'afficher."))

    # lectures d'étrier sous l'image dont elles sont tirées
    cards = []
    if head:
        unit = head["unit"]
        value = decimal if unit == "mm" else (lambda v: f"{round(v)}")
        for kind in ("hc", "bpd", "ofd"):
            cards.append(ui.readout(MEASURE_LABELS[kind], value(head[kind]), unit, title=MEASURE_NAMES[kind],
                                    meta=f"AG {head['ga_label']}" if kind == "hc" and head.get("ga_label") else None))
    if abdomen:
        unit = abdomen["unit"]
        value = decimal(abdomen["ac"]) if unit == "mm" else f"{round(abdomen['ac'])}"
        cards.append(ui.readout(MEASURE_LABELS["ac"], value, unit, title=MEASURE_NAMES["ac"],
                                meta=f"AG {abdomen['ga_label']}" if abdomen.get("ga_label") else None))
    if cards:
        st.html(ui.readouts(cards))
    if head and reference is not None and reference.hc_mm and head["unit"] == "mm":
        gap = head["hc"] - reference.hc_mm
        st.caption(f"PC de référence HC18 : {mm(reference.hc_mm)} (écart du modèle : {mm(gap)}).")
    if abdomen:
        label, tone, icon_name = QUALITY.get(abdomen.get("quality"), ("Coupe non évaluée", None, "help"))
        st.html(ui.chips(ui.chip(label, tone, icon_name,
                                 title="Part de l'abdomen que le modèle classe en coupe optimale : "
                                       f"{percent(abdomen.get('optimal_fraction'))}")))
    if structures:
        items = []
        for name, info in structures.items():
            detail = f", {mm2(info['area_mm2'])}" if info["present"] and info.get("area_mm2") else ""
            seen = ("visible" if info["present"] else "non visible") + ("s" if name in PLURAL else "")
            items.append(ui.chip(f"{info['label_fr']} : {seen}{detail}", "ok" if info["present"] else None,
                                 "check" if info["present"] else "remove"))
        st.html('<p style="margin:.4rem 0 .3rem;font-weight:650">Structures cérébrales</p>' + ui.chips(*items))
        st.caption("Une structure « non visible » peut simplement être hors de la coupe : ce n'est pas un "
                   "diagnostic.")

# sous le bouton : erreurs, avertissements, plan reconnu, temps de calcul
with settings:
    if error is not None:
        if error.status == 503:
            st.warning(error.message, icon=":material/info:")
            if session.is_admin():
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
                st.caption("Un administrateur peut recharger les modèles après leur export.")
        else:
            session.show_error(error)

    if result:
        for warning in result["warnings"]:
            st.warning(warning, icon=":material/warning:")
    if plane:
        with st.container(border=True):
            st.markdown(f"**Plan reconnu : {plane_fr(plane['label'])}**")
            st.caption(f"Confiance du modèle de plans (M1) : {percent(plane['confidence'])}.")
            st.plotly_chart(charts.plane_probabilities_figure(plane, theme.colors()), theme="streamlit",
                            config=charts.CONFIG, key="probabilites_plans")
    if timings:
        stages = [f"{STAGE_NAMES[k]} {timings[k]:.0f} ms" for k in STAGE_NAMES if k in timings]
        st.caption(f"Temps de calcul : {timings.get('total', 0):.0f} ms au total ({', '.join(stages)}).")

# mesures en mm : on peut les ajouter au suivi d'une patiente (elles restent « à valider »)
measures = []
if head and head["unit"] == "mm":
    measures += [(kind, head[kind], head.get("model_version")) for kind in ("hc", "bpd", "ofd")]
if abdomen and abdomen["unit"] == "mm":
    measures.append(("ac", abdomen["ac"], abdomen.get("model_version")))
if measures:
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
        st.caption(", ".join(f"{MEASURE_LABELS[k]} {mm(v)}" for k, v, _ in measures)
                   + " : enregistrées comme proposées par l'IA, à valider ensuite dans le dossier.")
        if st.form_submit_button("Ajouter à son suivi", type="primary", icon=":material/save:"):
            if patient is None:
                st.error("Choisissez une patiente.")
            else:
                kinds = "céphaliques" if not abdomen else "abdominales" if not head else "céphaliques et abdominales"
                try:
                    api.create_exam(patient["id"], exam_date,
                                    [{"kind": k, "value_mm": round(v, 1), "source": "ia", "model_version": version}
                                     for k, v, version in measures],
                                    f"Mesures {kinds} proposées par FetoVision (IA), à valider.")
                except ApiError as exc:
                    session.show_error(exc)
                else:
                    session.flash("Mesures ajoutées au suivi : validez-les dans les examens ci-dessous.")
                    st.switch_page("views/dossier.py", query_params={"id": str(patient["id"])})
elif result and (head or abdomen):
    st.caption("Mesures en pixels : renseignez la taille du pixel pour pouvoir les ajouter au suivi.")
