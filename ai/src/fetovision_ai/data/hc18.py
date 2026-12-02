"""Jeu HC18 (Zenodo 10.5281/zenodo.1327317) : segmentation de la tête fœtale + PC de référence.

Deux présentations du même jeu sont acceptées, sans dépendre de leur rangement en dossiers :

- l'archive Zenodo (`python scripts/download_data.py hc18`, data/raw/hc18) :
  training_set/000_HC.png, 000_HC_Annotation.png... et training_set_pixel_size_and_HC.csv ;
- le jeu préparé par l'équipe (`python scripts/download_data.py --prepares`, data/raw/hc18_v2) :
  000_HC.png, 000_HC_masque.png (masque plein de la tête) et inventaire_hc18.csv
  (taille du pixel, PC, contrôles). Les masques de structures (data/raw/hc18_structures :
  000_HC_structures.png, 0 fond, 1 cerveau, 2 CSP, 3 ventricules) s'y ajoutent avec
  attach_structures.

Sans masque plein, les contours d'ellipse annotés sont convertis en masques (cache dans
data/processed/hc18/). Le découpage train / validation / test est celui de référence de
l'équipe, data/splits/hc18.csv (voir data/README.md) : un examen (préfixe du nom de fichier)
n'est jamais dans deux parties.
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
from .splits import grouped_split as grouped_split  # réexport (tests, nnU-Net)
from .splits import versioned_split

STRUCTURE_CLASSES = ("fond", "cerveau", "csp", "ventricules")


@dataclass
class HC18Record:
    image_path: Path
    annotation_path: Path | None
    pixel_size_mm: float
    hc_mm: float | None
    subject_id: str
    mask_path: Path | None = None        # masque plein déjà préparé (jeu de l'équipe)
    structures_path: Path | None = None  # masque des structures cérébrales (0 à 3)

    @property
    def name(self) -> str:
        return self.image_path.name


def _is_hidden(path: Path) -> bool:
    return path.name.startswith("._") or "__MACOSX" in path.parts


def index_files(root: Path, pattern: str = "*.png") -> dict[str, Path]:
    """{nom de fichier: chemin} de tout ce qui correspond à `pattern` sous root (sous-dossiers compris)."""
    return {p.name: p for p in sorted(Path(root).rglob(pattern)) if p.is_file() and not _is_hidden(p)}


def find_training_dir(root: Path) -> Path:
    """Dossier training_set de l'archive Zenodo (gardé pour les scripts qui en ont besoin)."""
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


def _metadata_table(root: Path) -> pd.DataFrame:
    """Table d'images : CSV officiel (training_set_pixel_size_and_HC.csv) ou inventaire de l'équipe."""
    root = Path(root)
    official = sorted(p for p in root.rglob("*pixel_size_and_HC*.csv") if not _is_hidden(p))
    if official:
        df = pd.read_csv(official[0])
        cols = list(df.columns)
        return pd.DataFrame({"image": df[_find_column(cols, "file")].astype(str).str.strip(),
                             "pixel_mm": df[_find_column(cols, "pixel")].astype(float),
                             "hc_mm": df[_find_column(cols, "circumference", "hc")].astype(float)})
    for inventory in sorted(p for p in root.rglob("inventaire*.csv") if not _is_hidden(p)):
        df = pd.read_csv(inventory)
        if {"image", "pixel_mm"} <= set(df.columns):
            out = pd.DataFrame({"image": df["image"].astype(str).str.strip(),
                                "pixel_mm": df["pixel_mm"].astype(float),
                                "hc_mm": df["pc_mm"].astype(float) if "pc_mm" in df else np.nan})
            for col in ("largeur", "hauteur", "masque"):
                if col in df:
                    out[col] = df[col]
            return out
    raise FileNotFoundError(
        f"Ni training_set_pixel_size_and_HC.csv ni inventaire_hc18.csv sous {root}. "
        "Lancez : python scripts/download_data.py --prepares (ou hc18)")


def _pixel_size_on_disk(image_path: Path, pixel_mm: float, width: float | None) -> float:
    """Taille du pixel de l'image réellement présente (corrigée si l'image a été redimensionnée)."""
    if width is None or not np.isfinite(width):
        return pixel_mm
    from PIL import Image

    with Image.open(image_path) as im:
        actual = im.size[0]
    return pixel_mm * float(width) / actual if actual and abs(actual - width) > 1 else pixel_mm


def load_records(root: Path) -> list[HC18Record]:
    """Images annotées de HC18 (archive Zenodo ou jeu préparé), avec taille du pixel et PC de référence."""
    root = Path(root)
    if not root.exists():
        raise FileNotFoundError(f"{root} introuvable. Lancez : python scripts/download_data.py --prepares")
    table = _metadata_table(root)
    pngs = index_files(root)
    records = []
    for row in table.itertuples(index=False):
        name = row.image
        if "_Annotation" in name or name.endswith(("_masque.png", "_structures.png")):
            continue
        img = pngs.get(name)
        if img is None:
            continue
        mask_name = getattr(row, "masque", None)
        mask = pngs.get(mask_name) if isinstance(mask_name, str) else None
        mask = mask or pngs.get(name.replace(".png", "_masque.png"))
        width = float(row.largeur) if hasattr(row, "largeur") and pd.notna(row.largeur) else None
        hc = float(row.hc_mm) if pd.notna(row.hc_mm) else None
        records.append(HC18Record(img, pngs.get(name.replace(".png", "_Annotation.png")),
                                  _pixel_size_on_disk(img, float(row.pixel_mm), width), hc,
                                  name.split("_")[0], mask_path=mask))
    if not records:
        raise FileNotFoundError(f"Aucune image HC18 trouvée sous {root}")
    return records


def attach_structures(records: list[HC18Record], root: Path) -> list[HC18Record]:
    """Ajoute à chaque image son masque de structures (000_HC_structures.png) s'il existe sous root."""
    masks = index_files(Path(root), "*_structures.png")
    if not masks:
        raise FileNotFoundError(f"Aucun masque *_structures.png sous {root}. "
                                "Lancez : python scripts/download_data.py hc18_structures")
    for rec in records:
        rec.structures_path = masks.get(rec.name.replace(".png", "_structures.png"))
    return records


def split_records(records: list[HC18Record], split_file: str | Path | None, val_fraction: float = 0.15,
                  test_fraction: float = 0.15, seed: int = 42) -> tuple[list, list, list]:
    """Découpage de référence (data/splits/hc18.csv) ; sans fichier, découpage calculé par examen."""
    if split_file:
        return versioned_split(records, split_file, key=lambda r: r.name, id_column="filename")
    return grouped_split(records, val_fraction, test_fraction, seed)


def ensure_masks(records: list[HC18Record], cache_dir: Path | None = None) -> dict[str, Path]:
    """Masque plein 0/1 de la tête pour chaque image : celui du jeu préparé s'il existe, sinon
    le contour annoté converti une seule fois (cache PNG propre à chaque dossier source,
    régénéré si l'annotation est plus récente que le masque)."""
    paths = {rec.name: rec.mask_path for rec in records if rec.mask_path is not None}
    to_convert = [rec for rec in records if rec.mask_path is None and rec.annotation_path is not None]
    if not to_convert:
        return paths
    if cache_dir is None:
        source = str(to_convert[0].image_path.parent.resolve())
        tag = hashlib.md5(source.encode("utf-8"), usedforsecurity=False).hexdigest()[:8]
        cache_dir = PROCESSED_DIR / "hc18" / f"masks_{tag}"
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    for rec in to_convert:
        out = cache_dir / rec.name.replace(".png", "_mask.png")
        if not out.exists() or out.stat().st_mtime < rec.annotation_path.stat().st_mtime:
            write_image(out, mask_from_annotation(read_grayscale(rec.annotation_path)))
        paths[rec.name] = out
    return paths


class HC18Dataset(Dataset):
    """Renvoie {'image': 1xHxW, 'mask': ..., 'index': i} ; les métadonnées sont dans .records.

    target="head" : masque binaire de la tête (1xHxW, float) ;
    target="structures" : carte d'étiquettes 0 fond, 1 cerveau, 2 CSP, 3 ventricules (HxW, entier).
    """

    def __init__(self, records: list[HC18Record], transform, mask_paths: dict[str, Path] | None = None,
                 target: str = "head"):
        if target not in ("head", "structures"):
            raise ValueError(f"Cible inconnue : {target}")
        self.target = target
        self.mask_paths = mask_paths or {}
        if target == "head":
            self.records = [r for r in records if r.name in self.mask_paths]
        else:
            self.records = [r for r in records if r.structures_path is not None]
        self.transform = transform

    def __len__(self) -> int:
        return len(self.records)

    def load_raw(self, i: int) -> tuple[np.ndarray, np.ndarray]:
        rec = self.records[i]
        img = read_grayscale(rec.image_path)
        if self.target == "structures":
            labels = read_grayscale(rec.structures_path)
            labels = np.where(labels < len(STRUCTURE_CLASSES), labels, 0).astype(np.uint8)
        else:
            labels = (read_grayscale(self.mask_paths[rec.name]) > 0).astype(np.uint8)
        if labels.shape != img.shape:  # quelques images HC18 ne font pas 800 x 540 : masque recalé
            import cv2

            labels = cv2.resize(labels, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
        return img, labels

    def __getitem__(self, i: int) -> dict:
        img, mask = self.load_raw(i)
        x, y = self.transform(img, mask)
        return {"image": x, "mask": y, "index": i}
