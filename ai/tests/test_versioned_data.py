"""Données versionnées de data/ : découpages identiques à l'entraînement, biométrie sur vraies images.

- data/splits/*.csv doit être exactement le découpage que calculent train_segmentation et
  train_classifier avec leur configuration (ai/configs/*.yaml). Changer de découpage se voit
  donc dans la revue : régénérer avec scripts/build_data_sample.py et le justifier.
- Les annotations HC18 de data/sample/ redonnent, via fetovision_core, le périmètre céphalique
  officiel du jeu : la chaîne biométrique est testée sur de vraies échographies.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import pytest
import yaml

from fetovision_ai.data.splits import grouped_split, patient_split
from fetovision_ai.data.tables import fetal_planes_index, find_column, read_table
from fetovision_core.biometry import head_biometry, mask_from_annotation
from fetovision_core.imaging import read_grayscale

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
REGENERATE = ("Le code ne produit plus le découpage versionné : régénérer avec "
              "python scripts/build_data_sample.py (ou le workflow « Données ») et le justifier.")


def rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def training_config(name: str) -> dict:
    return yaml.safe_load((ROOT / "ai" / "configs" / name).read_text(encoding="utf-8"))


@dataclass(frozen=True)
class Record:
    name: str
    subject_id: str


def test_hc18_split_is_the_training_split():
    versioned = {r["filename"]: r["split"] for r in rows(DATA / "splits" / "hc18.csv")}
    meta = read_table(DATA / "metadata" / "hc18" / "training_set_pixel_size_and_HC.csv")
    names = [str(n).strip() for n in meta[find_column(meta, "file")]]
    records = [Record(n, n.split("_")[0]) for n in names if n in versioned]  # même règle que load_records
    assert len(records) == len(versioned) > 900
    cfg = training_config("hc18_segmentation.yaml")
    parts = grouped_split(records, float(cfg["data"]["val_fraction"]), float(cfg["data"]["test_fraction"]),
                          int(cfg["seed"]))
    computed = {r.name: split for split, part in zip(("train", "val", "test"), parts) for r in part}
    assert computed == versioned, REGENERATE


def test_fetal_planes_split_is_the_training_split():
    versioned = {r["image"]: r["split"] for r in rows(DATA / "splits" / "planes.csv")}
    meta = read_table(DATA / "metadata" / "planes" / "FETAL_PLANES_DB_data.csv")
    index = fetal_planes_index(meta, versioned.keys())
    assert len(index) == len(versioned) > 12000
    cfg = training_config("planes_classifier.yaml")
    train, val = patient_split(index[index["split"] == "train"], float(cfg["data"]["val_fraction"]),
                               int(cfg["seed"]))
    computed = {**dict.fromkeys(train["image"], "train"), **dict.fromkeys(val["image"], "val"),
                **dict.fromkeys(index.loc[index["split"] == "test", "image"], "test")}
    assert computed == versioned, REGENERATE


HC18_SAMPLE = [r for r in rows(DATA / "MANIFEST.csv") if r["path"].startswith("sample/hc18/") and r["kind"] == "image"]


def test_hc18_sample_is_present():
    assert len(HC18_SAMPLE) >= 3, "échantillon HC18 absent : python scripts/build_data_sample.py"


@pytest.mark.parametrize("row", HC18_SAMPLE, ids=lambda r: Path(r["path"]).name)
def test_biometry_reproduces_official_head_circumference(row):
    annotation = read_grayscale(DATA / row["path"].replace(".png", "_Annotation.png"))
    bio = head_biometry(mask_from_annotation(annotation), float(row["pixel_size_mm"]))
    assert bio is not None and bio["unit"] == "mm"
    assert bio["hc"] == pytest.approx(float(row["hc_mm"]), rel=0.03)
