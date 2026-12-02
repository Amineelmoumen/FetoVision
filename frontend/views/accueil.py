"""Accueil : où en est le cabinet, que faire ensuite, quels modèles d'IA sont prêts."""
from __future__ import annotations

import streamlit as st

from fetovision_ui import session
from fetovision_ui.api import ApiError
from fetovision_ui.format import MODELS, count, count_of, format_date

PATIENTES, DOSSIER, ANALYSE, MODELES = ("views/patientes.py", "views/dossier.py", "views/analyse.py",
                                        "views/modeles.py")
RECENT = 5

st.title("FetoVision")
st.caption("Suivi de grossesse par échographie : plan reconnu, contours et biométrie proposés par des modèles "
           "entraînés from scratch, validés par le médecin.")
session.show_flash()
api = session.client()

try:
    patients = api.list_patients()
    loaded = api.models()
except ApiError as exc:
    session.show_error(exc)
    st.stop()

patients_box, exams_box, models_box = st.columns(3, gap="medium")
patients_box.metric("Patientes", count(len(patients)), border=True)
exams_box.metric("Examens enregistrés", count(sum(p["exam_count"] for p in patients)), border=True)
models_box.metric("Modèles d'IA prêts", f"{len(loaded)} sur {len(MODELS)}", border=True,
                  help="Modèles ONNX chargés par l'API (models/onnx)")

st.subheader("Que voulez-vous faire ?")
new, analyse, open_file = st.columns(3, gap="medium")
with new.container(border=True, height="stretch"):
    st.markdown("**:material/person_add: Nouvelle patiente**")
    st.caption("Code pseudonyme et date des dernières règles : jamais de nom ni de numéro de CIN.")
    if st.button("Créer un dossier", key="accueil_nouvelle", width="stretch"):
        st.switch_page(PATIENTES, query_params={"nouvelle": "1"})
with analyse.container(border=True, height="stretch"):
    st.markdown("**:material/image_search: Analyser une échographie**")
    st.caption("Plan reconnu, contour de la tête ou de l'abdomen, mesures en mm et âge gestationnel.")
    if st.button("Ouvrir l'analyse", key="accueil_analyse", type="primary", width="stretch"):
        st.switch_page(ANALYSE)
with open_file.container(border=True, height="stretch"):
    st.markdown("**:material/folder_shared: Ouvrir un dossier**")
    chosen = st.selectbox("Dossier", patients, index=None, format_func=lambda p: p["code"],
                          placeholder="Choisir une patiente…", label_visibility="collapsed",
                          disabled=not patients)
    if st.button("Ouvrir le dossier", key="accueil_ouvrir", width="stretch", disabled=chosen is None):
        st.switch_page(DOSSIER, query_params={"id": str(chosen["id"])})

recent, models = st.columns([3, 2], gap="large")
with recent:
    st.subheader("Derniers dossiers")
    if not patients:
        st.info("Aucune patiente pour l'instant : commencez par « Créer un dossier ».", icon=":material/info:")
    else:
        latest = sorted(patients, key=lambda p: p["created_at"], reverse=True)[:RECENT]
        for p in latest:
            with st.container(horizontal=True, vertical_alignment="center", gap="small"):
                st.markdown(f"**{p['code']}**", width="stretch")
                st.caption(f"{p['ga_today_label'] or 'terme inconnu'} · {count_of(p['exam_count'], 'examens')} · "
                           f"créé le {format_date(p['created_at'])}", width="content")
                if st.button("Ouvrir", key=f"ouvrir_{p['id']}", type="tertiary", icon=":material/arrow_forward:"):
                    st.switch_page(DOSSIER, query_params={"id": str(p["id"])})
        if len(patients) > RECENT:
            st.page_link(PATIENTES, label=f"Les {len(patients)} patientes", icon=":material/groups:")

with models:
    st.subheader("Modèles d'IA")
    for key, (name, module, _) in MODELS.items():
        ready = key in loaded
        with st.container(horizontal=True, vertical_alignment="center", gap="small"):
            st.markdown(f"{module} · {name}", width="stretch")
            st.badge("prêt" if ready else "à entraîner", color="green" if ready else "gray",
                     icon=":material/check:" if ready else None)
    st.page_link(MODELES, label="Détail des modèles et des données", icon=":material/model_training:")

st.subheader("Le parcours d'un examen")
steps = st.columns(4, gap="small")
for column, (title, text) in zip(steps, (
        ("1. Dossier", "Créer la patiente avec son code et sa DDR."),
        ("2. Analyse", "Téléverser l'échographie : plan, contour et mesures proposés par l'IA."),
        ("3. Validation", "Vérifier l'image annotée, puis ajouter les mesures au suivi."),
        ("4. Suivi", "Courbe de croissance, percentiles et compte rendu PDF dans le dossier."))):
    with column.container(border=True, height="stretch"):
        st.markdown(f"**{title}**")
        st.caption(text)
