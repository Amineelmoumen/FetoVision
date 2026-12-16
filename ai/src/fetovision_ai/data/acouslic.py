"""ACOUSLIC-AI en images 2D (jeu préparé par l'équipe, data/raw/acouslic_2d) : abdomen fœtal, M3.

Le jeu public (Zenodo 10.5281/zenodo.12697994, 38 Go) contient 300 cas de 6 balayages à
l'aveugle. L'équipe en a extrait des images 2D (744 x 562 pixels, 0,28 mm) :

    {cas}_{indice}.png            image du balayage
    {cas}_{indice}_masque.png     masque de l'abdomen (vide pour les images sans abdomen)
    inventaire_verifie.csv        une ligne par image : cas, patiente, balayage, classe
                                  (0 sans abdomen, 1 coupe optimale, 2 sous-optimale),
                                  taille du pixel, PA de référence du balayage, retenue...

L'emplacement des fichiers dans l'archive n'a pas d'importance (recherche par nom). Le
découpage est celui de référence, data/splits/acouslic.csv : un cas (et une patiente) n'est
jamais dans deux parties.

La carte d'étiquettes d'une image vaut 0 hors de l'abdomen et la classe de l'image dedans
(1 optimale, 2 sous-optimale) : un seul réseau apprend à la fois à contourer l'abdomen et à
reconnaître la coupe où le mesurer.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from torch.utils.data import Dataset

from fetovision_core.imaging import read_grayscale

from .hc18 import index_files
from .splits import versioned_split

ABDOMEN_CLASSES = ("fond", "abdomen_optimal", "abdomen_sous_optimal")
FRAME_TYPES = {0: "sans abdomen", 1: "optimale", 2: "sous-optimale"}


@dataclass
class AcouslicFrame:
    image_path: Path
    mask_path: Path | None
    case_id: str
    subject_id: str
    frame_class: int          # 0 sans abdomen, 1 optimale, 2 sous-optimale
    sweep: int
    frame_index: int
    pixel_size_mm: float
    ac_reference_mm: float | None   # PA de référence du balayage (mesure experte), vide sinon
    ac_mask_mm: float | None        # PA recalculé sur le masque de référence de l'image

    @property
    def name(self) -> str:
        return self.image_path.name


def _inventory(root: Path) -> pd.DataFrame:
    candidates = sorted(p for p in Path(root).rglob("inventaire*.csv") if not p.name.startswith("._"))
    candidates.sort(key=lambda p: p.name != "inventaire_verifie.csv")  # l'inventaire vérifié d'abord
    for path in candidates:
        df = pd.read_csv(path)
        if {"image", "cas", "classe"} <= set(df.columns):
            return df
    raise FileNotFoundError(f"inventaire_verifie.csv introuvable sous {root}. "
                            "Lancez : python scripts/download_data.py acouslic_2d")


def _number(value) -> float | None:
    return float(value) if pd.notna(value) and str(value).strip() != "" else None


def load_frames(root: Path, retained_only: bool = True, include_negatives: bool = True) -> list[AcouslicFrame]:
    """Images 2D d'ACOUSLIC-AI présentes sur le disque, décrites par l'inventaire de l'équipe."""
    root = Path(root)
    if not root.exists():
        raise FileNotFoundError(f"{root} introuvable. Lancez : python scripts/download_data.py acouslic_2d")
    df = _inventory(root)
    pngs = index_files(root)
    frames = []
    for row in df.itertuples(index=False):
        if retained_only and "retenue" in df.columns and str(row.retenue).strip().lower() not in ("true", "1"):
            continue
        frame_class = int(row.classe)
        if frame_class == 0 and not include_negatives:
            continue
        image = pngs.get(str(row.image))
        if image is None:
            continue
        mask_name = getattr(row, "masque", None)
        frames.append(AcouslicFrame(
            image_path=image,
            mask_path=pngs.get(str(mask_name)) if isinstance(mask_name, str) else None,
            case_id=str(row.cas), subject_id=str(getattr(row, "patiente", row.cas)),
            frame_class=frame_class, sweep=int(getattr(row, "balayage", 0) or 0),
            frame_index=int(getattr(row, "indice_image", 0) or 0),
            pixel_size_mm=float(getattr(row, "pixel_mm_x", 0.28) or 0.28),
            ac_reference_mm=_number(getattr(row, "pa_reference_mm", None)),
            ac_mask_mm=_number(getattr(row, "pa_recalcule_mm", None))))
    if not frames:
        raise FileNotFoundError(f"Aucune image ACOUSLIC trouvée sous {root} (inventaire sans fichier PNG ?)")
    return frames


def split_frames(frames: list[AcouslicFrame], split_file: str | Path) -> tuple[list, list, list]:
    """Découpage de référence par cas (data/splits/acouslic.csv)."""
    return versioned_split(frames, split_file, key=lambda f: f.case_id, id_column="uuid")


def case_reference_ac(frames: list[AcouslicFrame]) -> dict[str, float]:
    """PA de référence d'un cas : médiane des PA de référence de ses balayages."""
    per_case: dict[str, dict[int, float]] = {}
    for f in frames:
        if f.ac_reference_mm is not None:
            per_case.setdefault(f.case_id, {})[f.sweep] = f.ac_reference_mm
    return {case: float(np.median(list(sweeps.values()))) for case, sweeps in per_case.items()}


class AcouslicDataset(Dataset):
    """Renvoie {'image': 1xHxW, 'mask': HxW (0, 1 ou 2), 'index': i} ; métadonnées dans .records."""

    def __init__(self, frames: list[AcouslicFrame], transform):
        self.records = frames
        self.transform = transform

    def __len__(self) -> int:
        return len(self.records)

    def load_raw(self, i: int) -> tuple[np.ndarray, np.ndarray]:
        rec = self.records[i]
        img = read_grayscale(rec.image_path)
        labels = np.zeros(img.shape, dtype=np.uint8)
        if rec.frame_class in (1, 2) and rec.mask_path is not None:
            mask = read_grayscale(rec.mask_path)
            if mask.shape != img.shape:
                import cv2

                mask = cv2.resize(mask, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
            labels[mask > 0] = rec.frame_class
        return img, labels

    def __getitem__(self, i: int) -> dict:
        img, labels = self.load_raw(i)
        x, y = self.transform(img, labels)
        return {"image": x, "mask": y, "index": i}
