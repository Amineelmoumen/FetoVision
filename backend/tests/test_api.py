import json
from datetime import date, timedelta

import cv2
import numpy as np
import pytest

from app.config import settings
from app.services import registry
from app.services.uploads import load_upload


def test_health(client):
    r = client.get("/api/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok" and body["database"] == "ok"
    assert body["models"] == []


def test_patient_exam_growth_and_report(client):
    exam_day = date(2026, 6, 1)
    lmp = exam_day - timedelta(weeks=38)
    r = client.post("/api/patients", json={"code": "P-0001", "lmp_date": lmp.isoformat()})
    assert r.status_code == 201, r.text
    pid = r.json()["id"]
    assert client.post("/api/patients", json={"code": "P-0001"}).status_code == 409

    exam = {"exam_date": exam_day.isoformat(), "measurements": [
        {"kind": "hc", "value_mm": 330}, {"kind": "ac", "value_mm": 340}, {"kind": "fl", "value_mm": 73}]}
    r = client.post(f"/api/patients/{pid}/exams", json=exam)
    assert r.status_code == 201, r.text
    a = r.json()["assessment"]
    assert a["efw_g"] == pytest.approx(3254, abs=10)
    assert a["ga_reference_label"] == "38 SA + 0 j"
    assert a["growth"]["code"] == "normal"

    g = client.get(f"/api/patients/{pid}/growth").json()
    assert len(g["points"]) == 1 and g["points"][0]["efw_percentile"] is not None
    assert g["reference"][0]["ga_weeks"] == 14

    exam_id = r.json()["id"]
    pdf = client.get(f"/api/patients/{pid}/exams/{exam_id}/report.pdf")
    assert pdf.status_code == 200
    assert pdf.headers["content-type"] == "application/pdf"
    assert pdf.content[:4] == b"%PDF"

    assert client.get("/api/patients").json()[0]["exam_count"] == 1
    assert client.delete(f"/api/patients/{pid}").status_code == 204
    assert client.get(f"/api/patients/{pid}").status_code == 404


def test_analyze_without_models_returns_503(client):
    ok, png = cv2.imencode(".png", np.zeros((64, 64), np.uint8))
    r = client.post("/api/analyze", files={"file": ("x.png", png.tobytes(), "image/png")})
    assert r.status_code == 503


def test_analyze_rejects_non_images(client):
    r = client.post("/api/analyze", files={"file": ("x.txt", b"pas une image", "text/plain")})
    assert r.status_code == 400


def test_auth_flow(client, monkeypatch):
    monkeypatch.setattr(settings, "auth_enabled", True)
    assert client.get("/api/patients").status_code == 401
    r = client.post("/api/auth/register", json={"email": "dr@emsi.ma", "password": "motdepasse123"})
    assert r.status_code == 201, r.text
    bad = client.post("/api/auth/token", data={"username": "dr@emsi.ma", "password": "faux-mot-de-passe"})
    assert bad.status_code == 401
    tok = client.post("/api/auth/token", data={"username": "dr@emsi.ma", "password": "motdepasse123"})
    headers = {"Authorization": f"Bearer {tok.json()['access_token']}"}
    assert client.get("/api/patients", headers=headers).status_code == 200
    assert client.get("/api/auth/me", headers=headers).json()["email"] == "dr@emsi.ma"


def test_dicom_pixel_size_is_read(tmp_path):
    pydicom = pytest.importorskip("pydicom")
    from pydicom.dataset import Dataset, FileMetaDataset
    from pydicom.uid import ExplicitVRLittleEndian, generate_uid

    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.6.1"  # Ultrasound Image Storage
    meta.MediaStorageSOPInstanceUID = generate_uid()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds = Dataset()
    ds.file_meta = meta
    ds.SOPClassUID, ds.SOPInstanceUID = meta.MediaStorageSOPClassUID, meta.MediaStorageSOPInstanceUID
    ds.Modality = "US"
    ds.Rows, ds.Columns = 32, 48
    ds.SamplesPerPixel, ds.PhotometricInterpretation = 1, "MONOCHROME2"
    ds.BitsAllocated, ds.BitsStored, ds.HighBit, ds.PixelRepresentation = 8, 8, 7, 0
    ds.PixelData = (np.arange(32 * 48) % 256).astype(np.uint8).tobytes()
    region = Dataset()
    region.PhysicalUnitsXDirection, region.PhysicalDeltaX = 3, 0.015  # cm/pixel
    ds.SequenceOfUltrasoundRegions = [region]
    path = tmp_path / "us.dcm"
    pydicom.dcmwrite(path, ds, enforce_file_format=True)

    img, px = load_upload(path.read_bytes(), "us.dcm")
    assert img.shape == (32, 48) and img.dtype == np.uint8
    assert px == pytest.approx(0.15)


def test_analyze_with_exported_models(client, tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    from fetovision_ai.data.synthetic import synthetic_head
    from fetovision_ai.export_onnx import export
    from fetovision_ai.models import build_classifier, build_segmenter

    ckpt_dir = tmp_path / "ckpt"
    ckpt_dir.mkdir()
    cls = build_classifier("fetonet", 6)
    torch.save({"task": "planes", "model_name": "fetonet",
                "model_kwargs": {"num_classes": 6, "in_channels": 1, "dropout": 0.3},
                "state_dict": cls.state_dict(), "input_size": 64,
                "classes": ["Fetal abdomen", "Fetal brain", "Fetal femur", "Fetal thorax",
                            "Maternal cervix", "Other"]}, ckpt_dir / "planes.pt")
    kwargs = {"in_channels": 1, "out_channels": 1, "base_channels": 8, "depth": 3, "dropout": 0.0}
    seg = build_segmenter("unet", **kwargs)
    torch.save({"task": "hc18", "model_name": "unet", "model_kwargs": kwargs, "state_dict": seg.state_dict(),
                "input_height": 64, "input_width": 96}, ckpt_dir / "hc18.pt")
    onnx_dir = tmp_path / "onnx"
    export(ckpt_dir / "planes.pt", onnx_dir)
    export(ckpt_dir / "hc18.pt", onnx_dir)
    monkeypatch.setattr(settings, "models_dir", onnx_dir)
    registry.reload_models()

    img, _, px, _ = synthetic_head(3)
    ok, png = cv2.imencode(".png", img)
    r = client.post("/api/analyze", files={"file": ("tete.png", png.tobytes(), "image/png")},
                    data={"pixel_size_mm": str(px), "force_head": "true"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["models_available"] == ["head", "planes"]
    assert set(body["plane"]["probabilities"]) >= {"Fetal brain"}
    assert body["overlay_png_base64"]


def export_multiclass(onnx_dir, name: str, task: str, classes: list[str], favored: int, h: int = 64, w: int = 96):
    """Petit U-Net exporté en ONNX dont la sortie favorise une classe partout (résultat déterministe)."""
    torch = pytest.importorskip("torch")
    from fetovision_ai.export_onnx import _torch_to_onnx
    from fetovision_ai.models import build_segmenter

    model = build_segmenter("unet", in_channels=1, out_channels=len(classes), base_channels=8, depth=3, dropout=0.0)
    with torch.no_grad():
        model.head.weight.zero_()
        model.head.bias.fill_(-5.0)
        model.head.bias[favored] = 5.0
    onnx_dir.mkdir(parents=True, exist_ok=True)
    _torch_to_onnx(model.eval(), torch.randn(2, 1, h, w), onnx_dir / f"{name}.onnx", 17)
    meta = {"task": task, "model_name": "unet", "classes": classes, "activation": "softmax", "input_height": h,
            "input_width": w, "normalization": "zscore_per_image", "exported_at": "2026-12-02T23:00:00",
            "metrics": {"val_dice": 0.9}, "trained_from_scratch": True}
    (onnx_dir / f"{name}.json").write_text(json.dumps(meta), encoding="utf-8")


def post_image(client, img, **data):
    ok, png = cv2.imencode(".png", img)
    return client.post("/api/analyze", files={"file": ("echo.png", png.tobytes(), "image/png")}, data=data)


def test_analyze_abdomen_and_brain_structures(client, tmp_path, monkeypatch):
    onnx_dir = tmp_path / "onnx"
    export_multiclass(onnx_dir, "abdomen_unet", "acouslic", ["fond", "abdomen_optimal", "abdomen_sous_optimal"], 1)
    export_multiclass(onnx_dir, "structures_unet", "hc18_structures", ["fond", "cerveau", "csp", "ventricules"], 1)
    monkeypatch.setattr(settings, "models_dir", onnx_dir)
    registry.reload_models()
    img = np.full((120, 160), 90, np.uint8)

    r = post_image(client, img, pixel_size_mm="0.28", target="abdomen")
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["target"] == "abdomen" and body["head"] is None
    abdomen = body["abdomen"]
    assert abdomen["unit"] == "mm" and abdomen["ac"] > 0 and abdomen["quality"] == "optimale"
    assert abdomen["ga_label"].endswith(" j") and abdomen["model_version"] == "2026-12-02T23:00:00"
    assert set(body["overlays"]) == {"contour"} and body["overlay_png_base64"] == body["overlays"]["contour"]
    assert {item["label"] for item in body["legend"]} >= {"Abdomen (contour du modèle)", "Ellipse de mesure"}

    body = post_image(client, img, pixel_size_mm="0.1", target="tete").json()
    assert body["target"] == "tete" and body["head"] is None and body["abdomen"] is None
    items = body["structures"]["items"]
    assert items["cerveau"]["present"] and not items["csp"]["present"] and not items["ventricules"]["present"]
    assert items["cerveau"]["area_mm2"] == pytest.approx(items["cerveau"]["area_px"] * 0.01)
    assert set(body["overlays"]) == {"structures"}
    assert any("Modèle de la tête absent" in w for w in body["warnings"])

    # sans classifieur de plans, « auto » mesure la tête si son modèle existe, sinon l'abdomen
    assert post_image(client, img, pixel_size_mm="0.28").json()["target"] == "abdomen"
    assert post_image(client, img, target="poumon").status_code == 422


def test_analyze_head_is_still_forced_by_the_old_parameter(client, tmp_path, monkeypatch):
    onnx_dir = tmp_path / "onnx"
    export_multiclass(onnx_dir, "abdomen_unet", "acouslic", ["fond", "abdomen_optimal", "abdomen_sous_optimal"], 2)
    monkeypatch.setattr(settings, "models_dir", onnx_dir)
    registry.reload_models()
    img = np.full((80, 100), 90, np.uint8)
    body = post_image(client, img, force_head="true").json()
    assert body["target"] == "tete" and any("Modèle de la tête absent" in w for w in body["warnings"])
    body = post_image(client, img, target="abdomen").json()  # sans taille de pixel : mesure en pixels
    assert body["abdomen"]["unit"] == "px" and body["abdomen"]["quality"] == "sous-optimale"
    assert any("sous-optimale" in w for w in body["warnings"]) and any("Taille de pixel" in w for w in body["warnings"])
    models = client.get("/api/models").json()
    assert models["abdomen"]["module"] == "M3" and models["abdomen"]["classes"][1] == "abdomen_optimal"
