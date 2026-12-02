"""Les lecteurs de données acceptent le format exact des archives Zenodo (reproduit en miniature)."""
import cv2
import numpy as np
import pandas as pd
import pytest
import torch

from fetovision_ai.data.hc18 import ensure_masks, grouped_split, load_records
from fetovision_ai.data.planes import PLANE_CLASSES, load_africa, load_fetal_planes_db, patient_split
from fetovision_ai.data.synthetic import synthetic_head, synthetic_plane


def make_fake_hc18(root, n_subjects=6):
    train = root / "training_set"
    train.mkdir(parents=True)
    rows = []
    for s in range(n_subjects):
        for suffix in ("HC", "2HC"):
            name = f"{s:03d}_{suffix}.png"
            img, mask, px, hc = synthetic_head(s * 10 + len(suffix))
            outline = np.zeros_like(mask)
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(outline, contours, -1, 255, 2)
            cv2.imwrite(str(train / name), img)
            cv2.imwrite(str(train / name.replace(".png", "_Annotation.png")), outline)
            rows.append({"filename": name, "pixel size(mm)": px, "head circumference (mm)": hc})
    pd.DataFrame(rows).to_csv(root / "training_set_pixel_size_and_HC.csv", index=False)


def make_fake_planes(root, n_patients=12):
    img_dir = root / "FETAL_PLANES_ZENODO" / "Images"
    img_dir.mkdir(parents=True)
    rows = []
    for p in range(n_patients):
        for k, plane in enumerate(PLANE_CLASSES):
            name = f"Patient{p:05d}_Plane{k}_1_of_1"
            cv2.imwrite(str(img_dir / f"{name}.png"), synthetic_plane(k, p * 10 + k, size=96))
            rows.append({"Image_name": name, "Patient_num": p, "Plane": plane,
                         "Brain_plane": "Trans-thalamic" if plane == "Fetal brain" else "Not A Brain",
                         "Operator": "Op. 1", "US_Machine": "Voluson E6", "Train ": int(p < 8)})
    pd.DataFrame(rows).to_csv(root / "FETAL_PLANES_ZENODO" / "FETAL_PLANES_DB_data.csv", sep=";", index=False)


def test_hc18_loader_and_grouped_split(tmp_path):
    make_fake_hc18(tmp_path / "hc18")
    records = load_records(tmp_path / "hc18")
    assert len(records) == 12
    tr, va, te = grouped_split(records, 0.2, 0.2, seed=0)
    ids = [{r.subject_id for r in part} for part in (tr, va, te)]
    assert not (ids[0] & ids[1] or ids[0] & ids[2] or ids[1] & ids[2])  # aucune patiente partagée
    masks = ensure_masks(records, tmp_path / "masks")
    m = cv2.imread(str(next(iter(masks.values()))), cv2.IMREAD_GRAYSCALE)
    assert set(np.unique(m)) == {0, 1}


def test_fetal_planes_db_loader(tmp_path):
    make_fake_planes(tmp_path / "planes")
    df = load_fetal_planes_db(tmp_path / "planes")
    assert len(df) == 12 * 6
    assert set(df["split"]) == {"train", "test"}
    assert df.loc[df["plane"] == "Maternal cervix", "label"].iloc[0] == 4
    train, val = patient_split(df[df["split"] == "train"], 0.25, seed=0)
    assert not set(train["patient"]) & set(val["patient"])


@pytest.mark.parametrize("sep", [",", ";"])
def test_africa_loader_is_flexible(tmp_path, sep):
    root = tmp_path / "africa" / "Zenodo_dataset" / "Malawi"
    root.mkdir(parents=True)
    rows = []
    for i, plane in enumerate(["Fetal abdomen", "Fetal brain", "Fetal femur", "Fetal thorax"]):
        cv2.imwrite(str(root / f"MW_{i}.png"), synthetic_plane(i, i, size=64))
        rows.append({"Filename": f"MW_{i}.png", "Plane": plane, "Patient_num": i, "Center": "Malawi"})
    pd.DataFrame(rows).to_csv(tmp_path / "africa" / "African_planes_database.csv", sep=sep, index=False)
    df = load_africa(tmp_path / "africa")
    assert sorted(df["label"]) == [0, 1, 2, 3]
    assert set(df["split"]) == {"external"}


# ---------------------------------------------------------------------------
# Jeux préparés par l'équipe (Google Drive) : rangement libre, recherche par nom de fichier
# ---------------------------------------------------------------------------
def make_fake_hc18_v2(root, n_subjects=4):
    """HC18 V2 : images et masques pleins dans des sous-dossiers quelconques + inventaire."""
    rows, split_rows = [], []
    for s in range(n_subjects):
        for suffix in ("HC", "2HC"):
            name = f"{s:03d}_{suffix}.png"
            img, mask, px, hc = synthetic_head(s * 10 + len(suffix))
            (root / "images" / "lot").mkdir(parents=True, exist_ok=True)
            (root / "masques").mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(root / "images" / "lot" / name), img)
            cv2.imwrite(str(root / "masques" / name.replace(".png", "_masque.png")), mask * 255)
            rows.append({"image": name, "patiente": f"{s:03d}", "pixel_mm": px, "pc_mm": hc, "largeur": 800,
                         "hauteur": 540, "masque": name.replace(".png", "_masque.png"), "retenue": True})
            split_rows.append({"filename": name, "subject": f"{s:03d}",
                               "split": ["train", "train", "val", "test"][s % 4] if suffix == "HC" or s else "exclue"})
    pd.DataFrame(rows).to_csv(root / "inventaire_hc18.csv", index=False)
    return pd.DataFrame(split_rows)


def test_hc18_prepared_layout_uses_masks_and_versioned_split(tmp_path):
    from fetovision_ai.data.hc18 import HC18Dataset, split_records
    from fetovision_ai.data.transforms import SegmentationTransform

    split = make_fake_hc18_v2(tmp_path / "hc18_v2")
    split.to_csv(tmp_path / "hc18.csv", index=False)
    records = load_records(tmp_path / "hc18_v2")
    assert len(records) == 8 and all(r.mask_path is not None and r.annotation_path is None for r in records)
    masks = ensure_masks(records, tmp_path / "cache")
    assert not (tmp_path / "cache").exists() or not any((tmp_path / "cache").iterdir())  # masques déjà prêts
    tr, va, te = split_records(records, tmp_path / "hc18.csv")
    assert [len(p) for p in (tr, va, te)] == [3, 2, 2]  # 000_2HC « exclue » est écartée
    ds = HC18Dataset(te, SegmentationTransform(64, 96, train=False), masks)
    item = ds[0]
    assert item["mask"].shape == (1, 64, 96) and set(item["mask"].unique().tolist()) == {0.0, 1.0}


def test_versioned_split_rejects_unknown_images(tmp_path):
    from fetovision_ai.data.hc18 import split_records

    make_fake_hc18_v2(tmp_path / "hc18_v2")
    pd.DataFrame([{"filename": "000_HC.png", "subject": "000", "split": "train"}]).to_csv(tmp_path / "s.csv",
                                                                                         index=False)
    with pytest.raises(ValueError, match="absent"):
        split_records(load_records(tmp_path / "hc18_v2"), tmp_path / "s.csv")


def test_hc18_structures_labels(tmp_path):
    from fetovision_ai.data.hc18 import HC18Dataset, attach_structures
    from fetovision_ai.data.synthetic import synthetic_structures
    from fetovision_ai.data.transforms import SegmentationTransform

    make_fake_hc18_v2(tmp_path / "hc18_v2", n_subjects=2)
    (tmp_path / "structures").mkdir()
    for name in ("000_HC.png", "001_HC.png"):  # 000_2HC et 001_2HC sans masque de structures
        _, labels, _ = synthetic_structures(3, shape=(540, 800))
        cv2.imwrite(str(tmp_path / "structures" / name.replace(".png", "_structures.png")), labels)
    records = attach_structures(load_records(tmp_path / "hc18_v2"), tmp_path / "structures")
    ds = HC18Dataset(records, SegmentationTransform(64, 96, train=False, multiclass=True), target="structures")
    assert len(ds) == 2
    item = ds[0]
    assert item["mask"].dtype == torch.long and item["mask"].shape == (64, 96)
    assert set(item["mask"].unique().tolist()) <= {0, 1, 2, 3} and 1 in item["mask"].unique().tolist()


def make_fake_acouslic_2d(root, cases=("cas-a", "cas-b", "cas-c")):
    from fetovision_ai.data.synthetic import synthetic_abdomen

    rows = []
    for c, case in enumerate(cases):
        for k, seed in enumerate((c * 10, c * 10 + 1, c * 10 + 2)):
            img, labels, cls, px, ac = synthetic_abdomen(seed)
            name = f"{case}_{k:03d}.png"
            folder = root / f"lot_{c + 1:02d}"
            folder.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(folder / name), img)
            cv2.imwrite(str(folder / name.replace(".png", "_masque.png")), (labels > 0).astype(np.uint8) * 255)
            rows.append({"image": name, "masque": name.replace(".png", "_masque.png"), "cas": case, "patiente": c,
                         "partie": "train", "indice_image": k, "balayage": 1, "indice_dans_balayage": k,
                         "classe": cls, "type": "", "surface_masque_px": int((labels > 0).sum()),
                         "pixel_mm_x": px, "pixel_mm_y": px, "largeur": 744, "hauteur": 562,
                         "pa_reference_mm": ac if cls == 1 else "", "pa_recalcule_mm": ac or "",
                         "retenue": k != 2 or c != 0, "raison": ""})
    pd.DataFrame(rows).to_csv(root / "inventaire_verifie.csv", index=False)
    return rows


def test_acouslic_2d_loader_and_labels(tmp_path):
    from fetovision_ai.data.acouslic import AcouslicDataset, case_reference_ac, load_frames, split_frames
    from fetovision_ai.data.transforms import SegmentationTransform

    rows = make_fake_acouslic_2d(tmp_path / "acouslic_2d")
    pd.DataFrame([{"uuid": c, "subject": i, "split": s} for i, (c, s) in
                  enumerate(zip(("cas-a", "cas-b", "cas-c"), ("train", "val", "test")))]).to_csv(
        tmp_path / "acouslic.csv", index=False)
    frames = load_frames(tmp_path / "acouslic_2d")
    assert len(frames) == 8  # une image non retenue par les contrôles
    tr, va, te = split_frames(frames, tmp_path / "acouslic.csv")
    assert {f.case_id for f in tr} == {"cas-a"} and {f.case_id for f in te} == {"cas-c"}
    ds = AcouslicDataset(frames, SegmentationTransform(72, 96, train=False, multiclass=True))
    for i, frame in enumerate(frames):
        _, labels = ds.load_raw(i)
        expected = {0} if frame.frame_class == 0 else {0, frame.frame_class}
        assert set(np.unique(labels).tolist()) == expected  # 0 hors abdomen, la classe de l'image dedans
    assert ds[0]["mask"].shape == (72, 96)
    refs = case_reference_ac(frames)
    assert set(refs) <= {"cas-a", "cas-b", "cas-c"}
    assert all(r["pa_reference_mm"] == "" or r["cas"] in refs for r in rows)


def load_check_script():
    import importlib.util
    import sys
    from pathlib import Path

    path = Path(__file__).resolve().parents[2] / "scripts" / "check_prepared_data.py"
    spec = importlib.util.spec_from_file_location("check_prepared_data", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_check_prepared_data_reports_problems(tmp_path, monkeypatch, capsys):
    """Le contrôle d'après téléchargement accepte un jeu complet et signale ce qui manque."""
    from fetovision_ai.data.synthetic import synthetic_structures

    script = load_check_script()
    split = make_fake_hc18_v2(tmp_path / "raw" / "hc18_v2")
    split.to_csv(tmp_path / "hc18.csv", index=False)
    (tmp_path / "raw" / "hc18_structures").mkdir()
    for name in split["filename"]:
        cv2.imwrite(str(tmp_path / "raw" / "hc18_structures" / name.replace(".png", "_structures.png")),
                    synthetic_structures(1)[1])
    make_fake_acouslic_2d(tmp_path / "raw" / "acouslic_2d")
    pd.DataFrame([{"uuid": c, "subject": i, "split": "train"} for i, c in enumerate(("cas-a", "cas-b", "cas-z"))]) \
        .to_csv(tmp_path / "acouslic.csv", index=False)  # cas-c absent du découpage, cas-z sans image
    monkeypatch.setattr(script, "RAW", tmp_path / "raw")
    monkeypatch.setattr(script, "PREPARED", {
        "hc18_v2": {"title": "HC18", "version": "test", "dest": "hc18_v2", "split": str(tmp_path / "hc18.csv")},
        "hc18_structures": {"title": "Structures", "version": "test", "dest": "hc18_structures",
                            "split": str(tmp_path / "hc18.csv")},
        "acouslic_2d": {"title": "ACOUSLIC", "version": "test", "dest": "acouslic_2d",
                        "split": str(tmp_path / "acouslic.csv")}})
    assert script.check_hc18_v2(script.PREPARED["hc18_v2"]) == []
    assert script.check_hc18_structures(script.PREPARED["hc18_structures"]) == []
    monkeypatch.setattr("sys.argv", ["check_prepared_data.py"])
    assert script.main() == 1  # ACOUSLIC : cas absents du découpage et cas sans image
    out = capsys.readouterr().out
    assert "absent" in out and "acouslic_2d" in out
