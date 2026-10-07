"""Les lecteurs de données acceptent le format exact des archives Zenodo (reproduit en miniature)."""
import cv2
import numpy as np
import pandas as pd
import pytest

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
