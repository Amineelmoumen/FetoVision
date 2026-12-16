"""Modèles et données : modèles d'IA chargés par l'API, jeux de données et découpages par patiente."""
from __future__ import annotations

import streamlit as st

from fetovision_ui import session
from fetovision_ui.api import ApiError
from fetovision_ui.catalog import PART_LABELS, PARTS, dataset_rows, load_catalog, split_summaries
from fetovision_ui.format import DASH, MODELS, classes_fr, count, count_of, format_date, percent

STATUS_COLORS = {"utilisé": "green", "préparé": "blue", "à la demande": "orange", "prévu": "gray",
                 "écarté": "red"}

st.title("Modèles et données")
st.caption("Tous les modèles sont entraînés from scratch (aucun poids pré-entraîné) sur des jeux publics, "
           "avec un découpage par patiente : une patiente n'est jamais à la fois à l'entraînement et au test.")
session.show_flash()
api = session.client()

# --- Modèles ------------------------------------------------------------------------------
title, action = st.columns([3, 2], vertical_alignment="center")
title.subheader("Modèles d'IA")
with action.container(horizontal=True, horizontal_alignment="right"):
    if session.is_admin() and st.button("Recharger les modèles", icon=":material/refresh:",
                                        help="Après un nouvel export ONNX dans models/onnx, sans redémarrer l'API."):
        try:
            loaded = api.reload_models()
        except ApiError as exc:
            session.show_error(exc)
        else:
            session.flash(f"Modèles chargés : {', '.join(loaded) or 'aucun'}.")
            st.rerun()
try:
    loaded = api.models()
except ApiError as exc:
    session.show_error(exc)
    st.stop()


def validation_score(meta: dict) -> str:
    metrics = meta.get("metrics") or {}
    for key, name in (("val_dice", "Dice"), ("val_macro_f1", "F1-macro")):
        if key in metrics:
            return f"{name} {percent(metrics[key])}"
    return DASH


st.dataframe(
    [{"Module": module, "Modèle": name, "Fichier": file,
      "État": "chargé" if key in loaded else "à entraîner",
      "Architecture": (loaded.get(key) or {}).get("model_name") or DASH,
      "Exporté le": format_date((loaded.get(key) or {}).get("exported_at")),
      "Validation": validation_score(loaded.get(key) or {}),
      "Classes": classes_fr((loaded.get(key) or {}).get("classes"))}
     for key, (name, module, file) in MODELS.items()],
    hide_index=True, width="stretch")
missing = [file for key, (_, _, file) in MODELS.items() if key not in loaded]
if missing:
    st.caption(f"À entraîner puis exporter dans models/onnx : {', '.join(missing)} (README, section « Entraîner "
               "les modèles », ou le notebook Kaggle/Colab), puis « Recharger les modèles ».")

# --- Données ------------------------------------------------------------------------------
st.subheader("Jeux de données")
catalog = load_catalog()
if catalog is None:
    st.info("Catalogue des données introuvable (data/catalog.yaml) : vérifiez FETOVISION_DATA_DIR.",
            icon=":material/info:")
else:
    rows = dataset_rows(catalog)
    shown = st.segmented_control("Jeux", ["Utilisés", "Tous"], default="Utilisés", required=True,
                                 label_visibility="collapsed")
    if shown == "Utilisés":
        rows = [r for r in rows if r.status in ("utilisé", "préparé", "à la demande")]
    st.dataframe([{"Jeu": r.title, "Statut": r.status, "Module": r.modules or DASH, "Rôle": r.usage,
                   "Licence": r.license, "Taille": r.size or DASH} for r in rows],
                 hide_index=True, width="stretch",
                 column_config={"Rôle": st.column_config.TextColumn("Rôle", width="large")})
    folder = (catalog.get("prepared") or {}).get("drive_folder")
    if folder:
        st.caption(f"Jeux préparés par l'équipe : [dossier partagé du Drive]({folder}), téléchargés par "
                   "`python scripts/download_data.py --prepares`. Licence et citation : celles du jeu d'origine.")

st.subheader("Découpages par patiente")
summaries = split_summaries()
if not summaries:
    st.info("Aucun découpage dans data/splits.", icon=":material/info:")
names = {"hc18": "HC18", "planes": "FETAL_PLANES_DB", "acouslic": "ACOUSLIC-AI"}
for column, summary in zip(st.columns(max(1, len(summaries)), gap="medium"), summaries):
    with column.container(border=True, height="stretch"):
        st.markdown(f"**{names.get(summary.key, summary.key)}** · {count_of(summary.total, summary.item_label)}")
        for part in (*PARTS, "exclue"):
            if part in summary.items:
                groups = summary.groups.get(part)
                detail = f" ({count_of(groups, summary.group_label)})" if groups and part != "exclue" else ""
                st.markdown(f"{PART_LABELS[part]} : **{count(summary.items[part])}**{detail}")
st.caption("Les découpages sont versionnés dans data/splits/ et lus tels quels par l'entraînement "
           "(voir data/README.md).")
