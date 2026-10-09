"""Lecture des tableaux de métadonnées des jeux de plans (sans PyTorch).

Partagé par les lecteurs d'images (planes.py) et par scripts/build_data_sample.py, qui
produit les découpages versionnés de data/splits/ : les deux appliquent exactement les
mêmes règles (colonnes reconnues, plans retenus, images ignorées).
"""
from __future__ import annotations

from collections.abc import Collection
from pathlib import Path

import pandas as pd

PLANE_CLASSES = ["Fetal abdomen", "Fetal brain", "Fetal femur", "Fetal thorax",
                 "Maternal cervix", "Other"]
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def read_table(path) -> pd.DataFrame:
    """CSV avec détection du séparateur ; noms de colonnes en minuscules, sans espaces autour."""
    df = pd.read_csv(path, sep=None, engine="python")
    df.columns = [str(c).strip().lower() for c in df.columns]
    return df


def find_column(df: pd.DataFrame, *keywords: str, required: bool = True) -> str | None:
    for col in df.columns:
        if any(k in col for k in keywords):
            return col
    if required:
        raise KeyError(f"Colonne {keywords} introuvable : {list(df.columns)}")
    return None


def plane_from_text(text: str) -> str | None:
    t = str(text).lower()
    if "abdo" in t:
        return "Fetal abdomen"
    if "brain" in t or "head" in t:
        return "Fetal brain"
    if "femur" in t or "fémur" in t:
        return "Fetal femur"
    if "thorax" in t or "heart" in t or "chest" in t:
        return "Fetal thorax"
    if "cervix" in t:
        return "Maternal cervix"
    if "other" in t:
        return "Other"
    return None


def fetal_planes_index(df: pd.DataFrame, image_stems: Collection[str]) -> pd.DataFrame:
    """Lignes de FETAL_PLANES_DB dont l'image existe : image, plane, label, patient, split."""
    c_img = find_column(df, "image")
    # la colonne principale s'appelle « plane » (ne pas confondre avec « brain_plane »)
    c_plane = "plane" if "plane" in df.columns else find_column(df, "plane")
    c_patient = find_column(df, "patient")
    c_train = find_column(df, "train")
    rows = []
    for _, r in df.iterrows():
        stem = Path(str(r[c_img]).strip()).stem
        plane = plane_from_text(r[c_plane])
        if stem not in image_stems or plane is None:
            continue
        rows.append({"image": stem, "plane": plane, "label": PLANE_CLASSES.index(plane),
                     "patient": str(r[c_patient]).strip(),
                     "split": "train" if int(float(r[c_train])) == 1 else "test"})
    return pd.DataFrame(rows, columns=["image", "plane", "label", "patient", "split"])
