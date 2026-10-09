"""Images de démonstration : l'échantillon versionné dans data/sample (voir data/README.md).

Le dossier des données vient de FETOVISION_DATA_DIR (défaut : data/ à la racine du dépôt ;
avec Docker Compose, data/sample et data/MANIFEST.csv sont montés dans /data).
"""
from __future__ import annotations

import csv
import os
from dataclasses import dataclass
from pathlib import Path

from .format import mm, plane_fr

DATASET_NAMES = {"hc18": "HC18", "planes": "FETAL_PLANES_DB", "africa": "Jeu africain"}


@dataclass(frozen=True)
class SampleImage:
    path: Path
    dataset: str
    label: str
    license: str
    source: str
    pixel_size_mm: float | None = None
    hc_mm: float | None = None

    @property
    def title(self) -> str:
        parts = [DATASET_NAMES.get(self.dataset, self.dataset), plane_fr(self.label), self.path.name]
        if self.hc_mm:
            parts.append(f"PC de référence {mm(self.hc_mm)}")
        return " · ".join(parts)


def data_dir() -> Path:
    default = Path(__file__).resolve().parents[2] / "data"
    return Path(os.environ.get("FETOVISION_DATA_DIR", default))


def _number(text: str) -> float | None:
    return float(text) if text else None


def sample_images(root: Path | None = None) -> list[SampleImage]:
    """Images de data/MANIFEST.csv présentes sur le disque (liste vide si l'échantillon est absent)."""
    root = root or data_dir()
    manifest = root / "MANIFEST.csv"
    if not manifest.is_file():
        return []
    with open(manifest, encoding="utf-8", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["kind"] == "image" and r["path"].startswith("sample/")]
    return [SampleImage(root / r["path"], r["dataset"], r["label"], r["license"], r["source"],
                        _number(r.get("pixel_size_mm", "")), _number(r.get("hc_mm", "")))
            for r in rows if (root / r["path"]).is_file()]
