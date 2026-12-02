"""Test de bout en bout sur données synthétiques : entraînement -> export ONNX -> inférence.

Vérifie qu'une machine est prête (dépendances, GPU éventuel) sans télécharger les données.
Durée : 1 à 2 minutes sur CPU.
"""
import subprocess
import sys
from pathlib import Path

import pytest

from fetovision_ai.data.synthetic import synthetic_head, synthetic_plane

CLS_ARGS = ["data.source=synthetic", "data.synthetic_size=48", "data.img_size=64", "data.num_workers=0",
            "model.name=fetonet", "train.epochs=1", "train.batch_size=16", "train.warmup_epochs=0",
            "mlflow.enabled=false"]
SEG_ARGS = ["data.source=synthetic", "data.synthetic_size=12", "data.height=64", "data.width=96",
            "data.num_workers=0", "model.base_channels=8", "model.depth=3", "train.epochs=1",
            "train.batch_size=4", "train.warmup_epochs=0", "train.hc_eval_every=1", "mlflow.enabled=false"]


def _train(module: str, args: list[str], out_dir: Path) -> Path:
    cmd = [sys.executable, "-m", module, *args, f"output_dir={out_dir.as_posix()}"]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-4000:]
    ckpts = list(out_dir.glob("*/best.pt"))
    assert ckpts, "aucun best.pt produit"
    return ckpts[0]


@pytest.mark.slow
def test_yolo_detection_from_scratch(tmp_path):
    pytest.importorskip("ultralytics")
    args = ["data.source=synthetic", "train.epochs=1", "train.imgsz=64", "train.batch=4", "train.workers=0",
            "train.plots=false", "train.amp=false", "device=cpu", "mlflow.enabled=false"]
    cmd = [sys.executable, "-m", "fetovision_ai.train_detection", *args, f"output_dir={tmp_path.as_posix()}"]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=900)
    assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-4000:]
    assert list(tmp_path.glob("*/weights/best.pt")), "aucun best.pt YOLO produit"


@pytest.mark.slow
def test_train_export_infer(tmp_path):
    from fetovision_ai.export_onnx import export
    from fetovision_core.inference import load_models

    cls_ckpt = _train("fetovision_ai.train_classifier", CLS_ARGS, tmp_path / "planes")
    seg_ckpt = _train("fetovision_ai.train_segmentation", SEG_ARGS, tmp_path / "hc18")
    onnx_dir = tmp_path / "onnx"
    export(cls_ckpt, onnx_dir)
    export(seg_ckpt, onnx_dir)

    models = load_models(onnx_dir)
    assert set(models) == {"planes", "head"}
    plane = models["planes"].predict(synthetic_plane(1, seed=5))
    assert abs(sum(plane["probabilities"].values()) - 1) < 1e-4
    img, _, px, _ = synthetic_head(7)
    seg = models["head"].predict(img, pixel_size_mm=px)
    assert seg["mask"].shape == img.shape


@pytest.mark.slow
@pytest.mark.parametrize("config, onnx_name, classes", [
    ("hc18_structures.yaml", "structures_unet", ["fond", "cerveau", "csp", "ventricules"]),
    ("acouslic_segmentation.yaml", "abdomen_unet", ["fond", "abdomen_optimal", "abdomen_sous_optimal"]),
])
def test_multiclass_segmentation_train_and_export(tmp_path, config, onnx_name, classes):
    """Structures cérébrales et abdomen : entraînement synthétique, export ONNX décrit par son .json."""
    import json

    import numpy as np
    import onnxruntime as ort

    from fetovision_ai.export_onnx import export

    args = [a for a in SEG_ARGS if not a.startswith("train.hc_eval_every")] + ["train.clinical_eval_every=1"]
    ckpt = _train("fetovision_ai.train_segmentation", ["--config", f"ai/configs/{config}", *args],
                  tmp_path / "runs")
    results = json.loads((ckpt.parent / "results.json").read_text(encoding="utf-8"))
    assert results["task"] in ("hc18_structures", "acouslic") and "dice" in results["test"]
    path = export(ckpt, tmp_path / "onnx")
    assert path.name == f"{onnx_name}.onnx"
    meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    assert meta["classes"] == classes and meta["activation"] == "softmax"
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    out = session.run(None, {"image": np.zeros((1, 1, meta["input_height"], meta["input_width"]), np.float32)})[0]
    assert out.shape == (1, len(classes), meta["input_height"], meta["input_width"])
