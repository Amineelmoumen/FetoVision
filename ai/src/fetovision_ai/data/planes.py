"""Plans échographiques standard.

- FETAL_PLANES_DB (Zenodo 10.5281/zenodo.3904280, CC BY 4.0) : 12 400 images de
  1 792 patientes, 6 classes, découpage officiel train/test par patiente (colonne
  « Train » : 896 patientes de chaque côté).
- Jeu africain (Zenodo 10.5281/zenodo.7540448, CC BY 4.0) : environ 450 images de
  5 pays (4 plans : abdomen, cerveau, fémur, thorax) acquises sur du matériel plus
  modeste. Utilisé comme test externe de généralisation.

Les lecteurs détectent automatiquement le séparateur et les noms de colonnes, pour
résister aux petites variations de format des archives.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from torch.utils.data import Dataset

from fetovision_core.imaging import read_grayscale

from .splits import patient_split as patient_split  # réexport (train_classifier)

# réexports : ces noms restent importables depuis ce module
from .tables import IMAGE_EXTENSIONS as IMAGE_EXTENSIONS
from .tables import PLANE_CLASSES as PLANE_CLASSES
from .tables import fetal_planes_index
from .tables import find_column as _column
from .tables import plane_from_text as _plane_from_text
from .tables import read_table as _read_csv


def _image_index(root: Path) -> dict[str, Path]:
    return {p.stem: p for p in Path(root).rglob("*") if p.suffix.lower() in IMAGE_EXTENSIONS}


def load_fetal_planes_db(root: str | Path) -> pd.DataFrame:
    """Colonnes renvoyées : path, image, plane, label, patient, split ('train' | 'test')."""
    root = Path(root)
    csvs = sorted(root.rglob("*FETAL_PLANES_DB_data*.csv")) or sorted(root.rglob("*.csv"))
    if not csvs:
        raise FileNotFoundError(
            f"CSV FETAL_PLANES_DB introuvable sous {root}. Lancez : python scripts/download_data.py planes")
    df = _read_csv(csvs[0])
    index = _image_index(root)
    out = fetal_planes_index(df, index.keys())
    out.insert(0, "path", out["image"].map(index))
    missing = len(df) - len(out)
    if missing:
        print(f"[FETAL_PLANES_DB] {missing} lignes ignorées (image absente ou plan inconnu)")
    return out


def load_africa(root: str | Path) -> pd.DataFrame:
    """Jeu africain : mêmes colonnes, split = 'external'."""
    root = Path(root)
    csvs = sorted(root.rglob("*.csv"))
    if not csvs:
        raise FileNotFoundError(f"CSV du jeu africain introuvable sous {root}")
    df = _read_csv(csvs[0])
    c_img = _column(df, "image", "file", "name")
    c_plane = _column(df, "plane", "class", "label")
    c_patient = _column(df, "patient", required=False)
    c_country = _column(df, "country", "center", "centre", required=False)
    index = _image_index(root)
    rows = []
    for _, r in df.iterrows():
        stem = Path(str(r[c_img]).strip()).stem
        plane = _plane_from_text(r[c_plane])
        if stem not in index or plane is None:
            continue
        rows.append({"path": index[stem], "plane": plane, "label": PLANE_CLASSES.index(plane),
                     "patient": str(r[c_patient]) if c_patient else stem,
                     "country": str(r[c_country]) if c_country else "",
                     "split": "external"})
    return pd.DataFrame(rows)


def class_weights(labels: np.ndarray, num_classes: int) -> np.ndarray:
    """Poids inversement proportionnels à la fréquence (classes très déséquilibrées)."""
    counts = np.bincount(labels, minlength=num_classes).astype(np.float64)
    counts[counts == 0] = 1.0
    w = counts.sum() / (num_classes * counts)
    return (w / w.mean()).astype(np.float32)


class PlanesDataset(Dataset):
    def __init__(self, df: pd.DataFrame, transform):
        self.df = df.reset_index(drop=True)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, i: int) -> dict:
        row = self.df.iloc[i]
        return {"image": self.transform(read_grayscale(row["path"])), "label": int(row["label"])}
