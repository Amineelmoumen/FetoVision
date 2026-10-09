"""Jeu HC18 (Zenodo 10.5281/zenodo.1327317) : segmentation de la tête fœtale + PC de référence.

Structure attendue après `python scripts/download_data.py hc18` :

    data/raw/hc18/
        training_set/000_HC.png, 000_HC_Annotation.png, ...
        training_set_pixel_size_and_HC.csv
        test_set/...            (non annoté : soumission au challenge uniquement)

Les annotations sont des contours d'ellipse : on les convertit en masques pleins
(cache dans data/processed/hc18/masks). Plusieurs images peuvent venir de la même
patiente (000_HC, 000_2HC...) : le découpage train/val/test est donc groupé par
patiente pour éviter toute fuite de données.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from torch.utils.data import Dataset

from fetovision_core.biometry import mask_from_annotation
from fetovision_core.imaging import read_grayscale, write_image

from ..paths import PROCESSED_DIR
from .splits import grouped_split as grouped_split  # réexport (train_segmentation, nnU-Net)


@dataclass
class HC18Record:
    image_path: Path
    annotation_path: Path | None
    pixel_size_mm: float
    hc_mm: float | None
    subject_id: str


def find_training_dir(root: Path) -> Path:
    root = Path(root)
    for candidate in (root / "training_set", *root.glob("*/training_set"), *root.glob("**/training_set")):
        if candidate.is_dir():
            return candidate
    raise FileNotFoundError(
        f"Dossier 'training_set' introuvable sous {root}. "
        "Lancez : python scripts/download_data.py hc18")


def _find_column(columns: list[str], *keywords: str) -> str:
    for col in columns:
        low = col.lower()
        if any(k in low for k in keywords):
            return col
    raise KeyError(f"Colonne contenant {keywords} introuvable dans {columns}")


def load_records(root: Path) -> list[HC18Record]:
    train_dir = find_training_dir(root)
    csv_candidates = sorted(train_dir.parent.glob("*pixel_size_and_HC*.csv")) or \
        sorted(Path(root).glob("**/*pixel_size_and_HC*.csv"))
    if not csv_candidates:
        raise FileNotFoundError("CSV training_set_pixel_size_and_HC.csv introuvable")
    df = pd.read_csv(csv_candidates[0])
    cols = list(df.columns)
    c_file = _find_column(cols, "file")
    c_px = _find_column(cols, "pixel")
    c_hc = _find_column(cols, "circumference", "hc")

    records = []
    for _, row in df.iterrows():
        name = str(row[c_file]).strip()
        img = train_dir / name
        ann = train_dir / name.replace(".png", "_Annotation.png")
        if not img.exists():
            continue
        records.append(HC18Record(img, ann if ann.exists() else None, float(row[c_px]),
                                  float(row[c_hc]), name.split("_")[0]))
    if not records:
        raise FileNotFoundError(f"Aucune image HC18 trouvée dans {train_dir}")
    return records


def ensure_masks(records: list[HC18Record], cache_dir: Path | None = None) -> dict[str, Path]:
    """Convertit (une seule fois) les annotations en masques pleins 0/1, mis en cache en PNG.

    Le cache est propre à chaque dossier source (empreinte du chemin) et régénéré si
    l'annotation est plus récente que le masque.
    """
    if cache_dir is None:
        source = str(records[0].image_path.parent.resolve()) if records else ""
        tag = hashlib.md5(source.encode("utf-8"), usedforsecurity=False).hexdigest()[:8]
        cache_dir = PROCESSED_DIR / "hc18" / f"masks_{tag}"
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    paths = {}
    for rec in records:
        if rec.annotation_path is None:
            continue
        out = cache_dir / rec.image_path.name.replace(".png", "_mask.png")
        if not out.exists() or out.stat().st_mtime < rec.annotation_path.stat().st_mtime:
            write_image(out, mask_from_annotation(read_grayscale(rec.annotation_path)))
        paths[rec.image_path.name] = out
    return paths


class HC18Dataset(Dataset):
    """Renvoie {'image': 1xHxW, 'mask': 1xHxW, 'index': i} ; les métadonnées sont dans .records."""

    def __init__(self, records: list[HC18Record], transform, mask_paths: dict[str, Path]):
        self.records = [r for r in records if r.image_path.name in mask_paths]
        self.transform = transform
        self.mask_paths = mask_paths

    def __len__(self) -> int:
        return len(self.records)

    def load_raw(self, i: int) -> tuple[np.ndarray, np.ndarray]:
        rec = self.records[i]
        return read_grayscale(rec.image_path), read_grayscale(self.mask_paths[rec.image_path.name])

    def __getitem__(self, i: int) -> dict:
        img, mask = self.load_raw(i)
        x, y = self.transform(img, mask)
        return {"image": x, "mask": y, "index": i}
