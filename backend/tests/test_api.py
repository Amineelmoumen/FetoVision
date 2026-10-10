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
                "trained_from_scratch": True,
                "model_kwargs": {"num_classes": 6, "in_channels": 1, "dropout": 0.3},
                "state_dict": cls.state_dict(), "input_size": 64,
                "classes": ["Fetal abdomen", "Fetal brain", "Fetal femur", "Fetal thorax",
                            "Maternal cervix", "Other"]}, ckpt_dir / "planes.pt")
    kwargs = {"in_channels": 1, "out_channels": 1, "base_channels": 8, "depth": 3, "dropout": 0.0}
    seg = build_segmenter("unet", **kwargs)
    torch.save({"task": "hc18", "model_name": "unet", "model_kwargs": kwargs, "state_dict": seg.state_dict(),
                "trained_from_scratch": True,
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
