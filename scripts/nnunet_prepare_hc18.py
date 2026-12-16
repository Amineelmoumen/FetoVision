"""Prépare HC18 au format nnU-Net v2 (Dataset501_HC18), entraînement from scratch.

    python scripts/nnunet_prepare_hc18.py
    nnUNetv2_plan_and_preprocess -d 501 --verify_dataset_integrity
    nnUNetv2_train 501 2d 0          # répéter pour les folds 1 à 4

La partie test est celle du découpage de référence (data/splits/hc18.csv), comme pour le
U-Net maison : la comparaison U-Net maison / nnU-Net est donc équitable. Les 5 folds de
validation croisée de nnU-Net sont tirés de l'entraînement + validation, GROUPÉS PAR EXAMEN.
Les images « exclue » (quasi-doublons) sont écartées. nnU-Net n'utilise aucun poids
pré-entraîné par défaut.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ai" / "src"))
sys.path.insert(0, str(ROOT / "core"))

from fetovision_ai.data.hc18 import ensure_masks, load_records, split_records  # noqa: E402
from fetovision_core.imaging import read_grayscale, write_image  # noqa: E402

DATASET_ID, DATASET_NAME = 501, "Dataset501_HC18"


def nnunet_dir(var: str, default: Path) -> Path:
    return Path(os.environ.get(var) or default)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--hc18-root", default=str(ROOT / "data" / "raw" / "hc18_v2"),
                   help="jeu préparé (défaut) ou archive Zenodo (data/raw/hc18)")
    p.add_argument("--split-file", default=str(ROOT / "data" / "splits" / "hc18.csv"))
    p.add_argument("--seed", type=int, default=42, help="tirage des 5 folds de validation croisée")
    args = p.parse_args()

    raw = nnunet_dir("nnUNet_raw", ROOT / "data" / "nnunet" / "raw") / DATASET_NAME
    pre = nnunet_dir("nnUNet_preprocessed", ROOT / "data" / "nnunet" / "preprocessed") / DATASET_NAME
    records = load_records(Path(args.hc18_root))
    masks = ensure_masks(records)
    # même partie test que train_segmentation.py ; nnU-Net fait sa propre validation croisée
    train, val, test = split_records(records, args.split_file)
    trainval = train + val

    for sub in ("imagesTr", "labelsTr", "imagesTs", "labelsTs"):
        (raw / sub).mkdir(parents=True, exist_ok=True)

    def case_id(rec) -> str:
        return "hc18_" + rec.image_path.stem.replace("_HC", "")

    for split, recs in (("Tr", trainval), ("Ts", test)):
        for rec in recs:
            cid = case_id(rec)
            write_image(raw / f"images{split}" / f"{cid}_0000.png", read_grayscale(rec.image_path))
            label = (read_grayscale(masks[rec.image_path.name]) > 0).astype("uint8")  # valeurs 0/1
            write_image(raw / f"labels{split}" / f"{cid}.png", label)

    dataset = {
        "channel_names": {"0": "US"},
        "labels": {"background": 0, "tete_foetale": 1},
        "numTraining": len(trainval),
        "file_ending": ".png",
        "name": "HC18 tete foetale (FetoVision)",
        "licence": "CC BY 4.0 - Zenodo 10.5281/zenodo.1327317",
    }
    (raw / "dataset.json").write_text(json.dumps(dataset, indent=2), encoding="utf-8")

    # 5 folds groupés par examen
    subjects = sorted({r.subject_id for r in trainval})
    random.Random(args.seed).shuffle(subjects)
    folds = [subjects[i::5] for i in range(5)]
    splits = []
    for k in range(5):
        val_ids = set(folds[k])
        splits.append({"train": [case_id(r) for r in trainval if r.subject_id not in val_ids],
                       "val": [case_id(r) for r in trainval if r.subject_id in val_ids]})
    pre.mkdir(parents=True, exist_ok=True)
    (pre / "splits_final.json").write_text(json.dumps(splits, indent=2), encoding="utf-8")

    print(f"{DATASET_NAME} prêt : {len(trainval)} images d'entraînement, {len(test)} de test")
    print(f"  données : {raw}")
    print(f"  folds groupés par examen : {pre / 'splits_final.json'}")
    print(f"\nÉtapes suivantes :\n  nnUNetv2_plan_and_preprocess -d {DATASET_ID} --verify_dataset_integrity"
          f"\n  nnUNetv2_train {DATASET_ID} 2d 0")


if __name__ == "__main__":
    main()
