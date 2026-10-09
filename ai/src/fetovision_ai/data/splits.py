"""Découpages train / validation / test groupés par patiente (sans PyTorch).

Une même patiente n'apparaît jamais dans deux parties : sinon des images d'une même
grossesse se retrouvent à l'entraînement et au test, et les scores sont trop optimistes.

Ces fonctions servent à l'entraînement (train_segmentation, train_classifier, nnU-Net) et à
scripts/build_data_sample.py, qui enregistre le résultat dans data/splits/. Le test
ai/tests/test_data_splits.py vérifie que le code et les fichiers versionnés restent d'accord.
"""
from __future__ import annotations

import random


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
