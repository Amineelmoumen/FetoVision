"""Contrôle des jeux préparés par l'équipe après téléchargement (data/raw/), avant d'entraîner.

    python scripts/check_prepared_data.py                       # tous les jeux préparés présents
    python scripts/check_prepared_data.py hc18_v2 acouslic_2d   # seulement certains

Pour chaque jeu : fichiers trouvés (quel que soit le rangement de l'archive), images de chaque
partie du découpage de référence (data/splits/), masques lisibles et valeurs attendues. Un
problème (archive incomplète, inventaire ou découpage qui ne correspond plus) arrête le script
avec un message clair : mieux vaut le voir ici qu'au bout d'une heure d'entraînement sur GPU.
"""
from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ai" / "src"))
sys.path.insert(0, str(ROOT / "core"))

from fetovision_ai.data.acouslic import FRAME_TYPES, load_frames, split_frames  # noqa: E402
from fetovision_ai.data.hc18 import attach_structures, load_records, split_records  # noqa: E402
from fetovision_ai.data.splits import read_split_file  # noqa: E402
from fetovision_core.imaging import read_grayscale  # noqa: E402

RAW = ROOT / "data" / "raw"
CATALOG = yaml.safe_load((ROOT / "data" / "catalog.yaml").read_text(encoding="utf-8"))
PREPARED = CATALOG.get("prepared", {}).get("datasets", {})


def values_of(paths: list[Path], limit: int = 40) -> set[int]:
    """Valeurs présentes dans quelques masques (répartis sur toute la liste)."""
    step = max(1, len(paths) // limit)
    found: set[int] = set()
    for path in paths[::step]:
        found |= set(np.unique(read_grayscale(path)).tolist())
    return found


def counts(parts) -> str:
    return ", ".join(f"{name} {len(p)}" for name, p in zip(("train", "val", "test"), parts))


def check_hc18_v2(spec: dict) -> list[str]:
    root = RAW / spec["dest"]
    records = load_records(root)
    problems = []
    with_mask = [r for r in records if r.mask_path is not None]
    print(f"  {len(records)} images, {len(with_mask)} masques pleins")
    if len(with_mask) < len(records):
        problems.append(f"{len(records) - len(with_mask)} image(s) sans masque *_masque.png")
    parts = split_records(records, ROOT / spec["split"])
    print(f"  découpage de référence : {counts(parts)}")
    split_of = read_split_file(ROOT / spec["split"], "filename")
    missing = sorted(set(split_of) - {r.name for r in records})
    if missing:
        problems.append(f"{len(missing)} image(s) du découpage absente(s) de l'archive (ex. {missing[:3]})")
    bad = values_of([r.mask_path for r in with_mask]) - {0, 1, 255}
    if bad:
        problems.append(f"valeurs inattendues dans les masques de la tête : {sorted(bad)}")
    px = [r.pixel_size_mm for r in records]
    print(f"  taille du pixel : {min(px):.3f} à {max(px):.3f} mm")
    return problems


def check_hc18_structures(spec: dict) -> list[str]:
    images = PREPARED.get("hc18_v2", {}).get("dest", "hc18_v2")
    records = attach_structures(load_records(RAW / images), RAW / spec["dest"])
    with_structures = [r for r in records if r.structures_path is not None]
    print(f"  {len(with_structures)} masques de structures pour {len(records)} images")
    problems = []
    if len(with_structures) < 0.95 * len(records):
        problems.append("moins de 95 % des images ont un masque de structures")
    found = values_of([r.structures_path for r in with_structures])
    print(f"  classes présentes : {sorted(found)} (0 fond, 1 cerveau, 2 CSP, 3 ventricules)")
    if not found <= {0, 1, 2, 3}:
        problems.append(f"valeurs inattendues dans les masques de structures : {sorted(found - {0, 1, 2, 3})}")
    return problems


def check_acouslic_2d(spec: dict) -> list[str]:
    frames = load_frames(RAW / spec["dest"])
    classes = Counter(f.frame_class for f in frames)
    print(f"  {len(frames)} images de {len({f.case_id for f in frames})} cas : "
          + ", ".join(f"{FRAME_TYPES[c]} {n}" for c, n in sorted(classes.items())))
    problems = []
    parts = split_frames(frames, ROOT / spec["split"])
    print(f"  découpage de référence (images) : {counts(parts)}")
    cases = set(read_split_file(ROOT / spec["split"], "uuid"))
    missing = sorted(cases - {f.case_id for f in frames})
    if missing:
        problems.append(f"{len(missing)} cas du découpage sans aucune image (ex. {missing[:2]})")
    positives = [f.mask_path for f in frames if f.frame_class in (1, 2) and f.mask_path is not None]
    if len(positives) < sum(n for c, n in classes.items() if c in (1, 2)):
        problems.append("des images avec abdomen n'ont pas de masque")
    if positives and values_of(positives) == {0}:
        problems.append("masques de l'abdomen vides")
    return problems


CHECKS = {"hc18_v2": check_hc18_v2, "hc18_structures": check_hc18_structures, "acouslic_2d": check_acouslic_2d}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("datasets", nargs="*", help=f"parmi {list(CHECKS)} (défaut : ceux présents dans data/raw)")
    args = p.parse_args()
    keys = args.datasets or [k for k in CHECKS if (RAW / PREPARED[k]["dest"]).is_dir()]
    if not keys:
        print("Aucun jeu préparé dans data/raw : python scripts/download_data.py --prepares")
        return 1
    failed = []
    for key in keys:
        spec = PREPARED[key]
        print(f"\n=== {spec['title']} ({spec['version']}) ===")
        try:
            problems = CHECKS[key](spec)
        except (FileNotFoundError, ValueError) as exc:
            problems = [str(exc)]
        for problem in problems:
            print(f"  PROBLÈME : {problem}")
        if problems:
            failed.append(key)
        else:
            print("  OK")
    if failed:
        print(f"\nÀ corriger avant d'entraîner : {failed} (prévenir R1 si l'archive du Drive a changé).")
        return 1
    print("\nJeux préparés prêts pour l'entraînement.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
