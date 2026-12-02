"""Catalogue des données et découpages par patiente, lus dans le dossier data/ du dépôt.

Même dossier que l'échantillon de démonstration (FETOVISION_DATA_DIR, voir samples.py) : avec
Docker Compose, data/catalog.yaml et data/splits/ y sont montés en lecture seule. Tout est
facultatif : sans ces fichiers, l'écran « Modèles et données » le dit simplement.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

from .samples import data_dir

PARTS = ("train", "val", "test")
PART_LABELS = {"train": "Entraînement", "val": "Validation", "test": "Test", "exclue": "Exclues"}
STATUS_ORDER = {"utilisé": 0, "préparé": 1, "à la demande": 2, "prévu": 3, "écarté": 4}
# colonne de l'identifiant de patiente (ou d'examen) dans data/splits/<jeu>.csv
GROUP_COLUMNS = ("subject", "patient")
GROUP_LABELS = {"hc18": "examens", "planes": "patientes", "acouslic": "patientes"}
ITEM_LABELS = {"hc18": "images", "planes": "images", "acouslic": "cas"}


@dataclass(frozen=True)
class DatasetRow:
    key: str
    title: str
    status: str
    modules: str
    usage: str
    license: str
    size: str


@dataclass(frozen=True)
class SplitSummary:
    key: str
    items: dict[str, int]       # nombre d'images (ou de cas) par partie
    groups: dict[str, int]      # nombre de patientes (ou d'examens) par partie
    item_label: str
    group_label: str

    @property
    def total(self) -> int:
        return sum(self.items.values())


def load_catalog(root: Path | None = None) -> dict | None:
    path = (root or data_dir()) / "catalog.yaml"
    if not path.is_file():
        return None
    import yaml

    return yaml.safe_load(path.read_text(encoding="utf-8"))


def dataset_rows(catalog: dict) -> list[DatasetRow]:
    """Jeux publics et jeux préparés par l'équipe, du plus utile au moins utile."""
    datasets = catalog.get("datasets", {})
    rows = [DatasetRow(key, spec["title"], spec.get("status", ""), ", ".join(spec.get("modules", [])),
                       spec.get("usage", ""), spec.get("license", ""), str(spec.get("size", "")))
            for key, spec in datasets.items()]
    for key, spec in ((catalog.get("prepared") or {}).get("datasets") or {}).items():
        origin = datasets.get(spec.get("from"), {})
        total = sum(int(f.get("bytes", 0)) for f in (spec.get("files") or {}).values())
        size = f"{total / 1e9:.1f} Go" if total > 1e9 else f"{total / 1e6:.0f} Mo"
        rows.append(DatasetRow(key, spec["title"], "préparé", ", ".join(spec.get("modules", [])),
                               f"{spec.get('content', '')} ({spec.get('version', '')})", origin.get("license", ""),
                               size.replace(".", ",")))
    return sorted(rows, key=lambda r: (STATUS_ORDER.get(r.status, 9), r.title))


def split_summaries(root: Path | None = None) -> list[SplitSummary]:
    """Effectifs de chaque partie des découpages versionnés (data/splits/*.csv)."""
    folder = (root or data_dir()) / "splits"
    out = []
    for path in sorted(folder.glob("*.csv")) if folder.is_dir() else []:
        with open(path, encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        if not rows or "split" not in rows[0]:
            continue
        group_col = next((c for c in GROUP_COLUMNS if c in rows[0]), None)
        items: dict[str, int] = {}
        groups: dict[str, set] = {}
        for r in rows:
            items[r["split"]] = items.get(r["split"], 0) + 1
            if group_col:
                groups.setdefault(r["split"], set()).add(r[group_col])
        key = path.stem
        out.append(SplitSummary(key, items, {k: len(v) for k, v in groups.items()},
                                ITEM_LABELS.get(key, "images"), GROUP_LABELS.get(key, "patientes")))
    return out
