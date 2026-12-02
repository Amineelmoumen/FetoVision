"""Données versionnées de data/ : découpages identiques à l'entraînement, biométrie sur vraies images.

- Découpage calculé (FETAL_PLANES_DB) : data/splits/planes.csv doit être exactement celui que
  calcule train_classifier avec sa configuration. Le changer se voit donc dans la revue.
- Découpages de référence de l'équipe (HC18, ACOUSLIC-AI) : l'entraînement lit le fichier
  lui-même (data.split_file) ; on vérifie qu'il couvre tout le jeu et qu'aucune patiente
  (examen pour HC18) n'est dans deux parties.
- L'échantillon HC18 de data/sample/ est pris dans la partie test, et ses annotations redonnent,
  via fetovision_core, le périmètre céphalique officiel : la chaîne biométrique est testée sur
  de vraies échographies.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import pytest
import yaml

from fetovision_ai.data.splits import EXCLUDED, PARTS, patient_split, read_split_file, versioned_split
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


def no_subject_in_two_parts(split_rows: list[dict]) -> list[str]:
    parts_of: dict[str, set] = {}
    for r in split_rows:
        if r["split"] != EXCLUDED:
            parts_of.setdefault(r["subject"], set()).add(r["split"])
    return sorted(s for s, parts in parts_of.items() if len(parts) > 1)


def test_hc18_reference_split_covers_the_official_images():
    split_rows = rows(DATA / "splits" / "hc18.csv")
    meta = read_table(DATA / "metadata" / "hc18" / "training_set_pixel_size_and_HC.csv")
    names = {str(n).strip() for n in meta[find_column(meta, "file")]}
    assert {r["filename"] for r in split_rows} == names, "chaque image annotée de HC18 doit avoir sa partie"
    assert all(r["subject"] == r["filename"].split("_")[0] for r in split_rows)  # examen = préfixe du nom
    assert not no_subject_in_two_parts(split_rows), "un examen HC18 dans plusieurs parties"
    counts = {part: sum(r["split"] == part for r in split_rows) for part in (*PARTS, EXCLUDED)}
    assert counts[EXCLUDED] <= 0.02 * len(split_rows), "trop d'images exclues"
    assert counts["test"] >= 100 and counts["val"] >= 100


@pytest.mark.parametrize("config", ["hc18_segmentation.yaml", "hc18_structures.yaml"])
def test_hc18_training_reads_the_versioned_split(config):
    cfg = training_config(config)
    assert cfg["data"]["split_file"] == "data/splits/hc18.csv"
    split_of = read_split_file(ROOT / cfg["data"]["split_file"], "filename")
    records = [Record(name, name.split("_")[0]) for name in sorted(split_of)]
    parts = versioned_split(records, ROOT / cfg["data"]["split_file"], key=lambda r: r.name)
    used = {r.name: part for part, recs in zip(PARTS, parts) for r in recs}
    assert used == {n: p for n, p in split_of.items() if p != EXCLUDED}


def test_acouslic_reference_split():
    split_rows = rows(DATA / "splits" / "acouslic.csv")
    assert len(split_rows) == len({r["uuid"] for r in split_rows}) == 300  # les 300 cas d'ACOUSLIC-AI
    assert {r["split"] for r in split_rows} == set(PARTS)
    assert not no_subject_in_two_parts(split_rows), "une patiente ACOUSLIC dans plusieurs parties"
    assert training_config("acouslic_segmentation.yaml")["data"]["split_file"] == "data/splits/acouslic.csv"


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


def test_hc18_sample_is_held_out():
    """Les images de démonstration ne sont jamais vues à l'entraînement."""
    split_of = {r["filename"]: r["split"] for r in rows(DATA / "splits" / "hc18.csv")}
    not_test = [Path(r["path"]).name for r in HC18_SAMPLE if split_of.get(Path(r["path"]).name) != "test"]
    assert not not_test, f"{not_test} hors de la partie test. " + REGENERATE


@pytest.mark.parametrize("row", HC18_SAMPLE, ids=lambda r: Path(r["path"]).name)
def test_biometry_reproduces_official_head_circumference(row):
    annotation = read_grayscale(DATA / row["path"].replace(".png", "_Annotation.png"))
    bio = head_biometry(mask_from_annotation(annotation), float(row["pixel_size_mm"]))
    assert bio is not None and bio["unit"] == "mm"
    assert bio["hc"] == pytest.approx(float(row["hc_mm"]), rel=0.03)
