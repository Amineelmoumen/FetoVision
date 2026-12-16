"""Découpages train / validation / test groupés par patiente (sans PyTorch).

Une même patiente n'apparaît jamais dans deux parties : sinon des images d'une même
grossesse se retrouvent à l'entraînement et au test, et les scores sont trop optimistes.

Deux sortes de découpages, décrites dans data/catalog.yaml (versioned.splits) :

- calculé : grouped_split / patient_split avec la graine et les fractions de la configuration
  d'entraînement (FETAL_PLANES_DB) ; scripts/build_data_sample.py en enregistre le résultat ;
- de référence : fichier data/splits/<jeu>.csv fixé par l'équipe (HC18, ACOUSLIC-AI), lu tel
  quel par versioned_split. La partie « exclue » écarte une image (quasi-doublon...).

ai/tests/test_versioned_data.py vérifie que le code et les fichiers versionnés restent d'accord.
"""
from __future__ import annotations

import csv
import random
from pathlib import Path

PARTS = ("train", "val", "test")
EXCLUDED = "exclue"


def grouped_split(records: list, val_fraction: float = 0.15, test_fraction: float = 0.15,
                  seed: int = 42) -> tuple[list, list, list]:
    """Découpage reproductible train/val/test groupé par patiente (attribut `subject_id`)."""
    subjects = sorted({r.subject_id for r in records})
    random.Random(seed).shuffle(subjects)
    n = len(subjects)
    n_test = max(1, round(n * test_fraction)) if test_fraction > 0 else 0
    n_val = max(1, round(n * val_fraction)) if val_fraction > 0 else 0
    test_ids = set(subjects[:n_test])
    val_ids = set(subjects[n_test:n_test + n_val])
    train = [r for r in records if r.subject_id not in test_ids | val_ids]
    val = [r for r in records if r.subject_id in val_ids]
    test = [r for r in records if r.subject_id in test_ids]
    return train, val, test


def patient_split(df, val_fraction: float = 0.15, seed: int = 42):
    """Validation tirée du train officiel (DataFrame avec une colonne « patient »), groupée par patiente."""
    from sklearn.model_selection import GroupShuffleSplit

    gss = GroupShuffleSplit(n_splits=1, test_size=val_fraction, random_state=seed)
    tr_idx, va_idx = next(gss.split(df, groups=df["patient"]))
    return df.iloc[tr_idx].reset_index(drop=True), df.iloc[va_idx].reset_index(drop=True)


def read_split_file(path: str | Path, id_column: str) -> dict[str, str]:
    """{identifiant: partie} d'un découpage de référence (data/splits/<jeu>.csv)."""
    with open(path, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows or id_column not in rows[0] or "split" not in rows[0]:
        raise ValueError(f"{path} : colonnes « {id_column} » et « split » attendues")
    unknown = sorted({r["split"] for r in rows} - {*PARTS, EXCLUDED})
    if unknown:
        raise ValueError(f"{path} : parties inconnues {unknown}")
    return {r[id_column]: r["split"] for r in rows}


def versioned_split(records: list, path: str | Path, key=lambda r: r.image_path.name,
                    id_column: str = "filename", strict: bool = True) -> tuple[list, list, list]:
    """Répartit `records` selon le découpage de référence ; les images « exclue » sont écartées.

    `key(record)` donne l'identifiant cherché dans la colonne `id_column`. Avec strict=True, un
    enregistrement absent du fichier est une erreur (découpage incomplet ou mauvais jeu de données).
    """
    split_of = read_split_file(path, id_column)
    parts: dict[str, list] = {p: [] for p in PARTS}
    missing = []
    for rec in records:
        part = split_of.get(key(rec))
        if part is None:
            missing.append(key(rec))
        elif part != EXCLUDED:
            parts[part].append(rec)
    if missing and strict:
        raise ValueError(f"{len(missing)} élément(s) absent(s) du découpage {Path(path).name} "
                         f"(ex. {missing[:3]}) : mauvais dossier de données ou découpage à mettre à jour")
    return parts["train"], parts["val"], parts["test"]
