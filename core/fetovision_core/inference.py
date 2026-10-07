"""Inférence ONNX (sans PyTorch) : classification des plans et segmentation de la tête.

Chaque modèle exporté est accompagné d'un fichier JSON « sidecar » qui décrit le
prétraitement (taille d'entrée, normalisation, classes). Le backend et la CLI
utilisent ce module, ce qui garantit le même prétraitement qu'à l'entraînement.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from .biometry import head_biometry, largest_component
from .imaging import letterbox_square, resize_for_segmentation, zscore

PLANE_LABELS_FR = {
    "Fetal abdomen": "Abdomen fœtal",
    "Fetal brain": "Cerveau fœtal",
    "Fetal femur": "Fémur fœtal",
    "Fetal thorax": "Thorax fœtal",
    "Maternal cervix": "Col maternel",
    "Other": "Autre",
}


def _softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - x.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


class OnnxModel:
    """Session onnxruntime + métadonnées (fichier .json à côté du .onnx)."""

    def __init__(self, onnx_path: str | Path):
        import onnxruntime as ort  # import local : le module reste importable sans onnxruntime

        self.path = Path(onnx_path)
        meta_path = self.path.with_suffix(".json")
        self.meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
        available = ort.get_available_providers()
        providers = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in available]
        self.session = ort.InferenceSession(str(self.path), providers=providers or None)
        self.input_name = self.session.get_inputs()[0].name

    def run(self, x: np.ndarray) -> np.ndarray:
        return self.session.run(None, {self.input_name: x.astype(np.float32)})[0]


class PlaneClassifier(OnnxModel):
    """Identifie le plan échographique (abdomen, cerveau, fémur, thorax, col, autre)."""

    def predict(self, img: np.ndarray) -> dict:
        size = int(self.meta.get("input_size", 224))
        classes = self.meta.get("classes", list(PLANE_LABELS_FR))
        x = zscore(letterbox_square(img, size))[None, None]
        probs = _softmax(self.run(x)[0])
        k = int(np.argmax(probs))
        return {
            "label": classes[k],
            "label_fr": PLANE_LABELS_FR.get(classes[k], classes[k]),
            "confidence": float(probs[k]),
            "probabilities": {c: float(p) for c, p in zip(classes, probs)},
        }


class HeadSegmenter(OnnxModel):
    """Segmente la tête fœtale puis calcule PC, BIP et DFO par ajustement d'ellipse."""

    def predict(self, img: np.ndarray, pixel_size_mm: float | None = None,
                threshold: float = 0.5) -> dict:
        h0, w0 = img.shape[:2]
        height = int(self.meta.get("input_height", 256))
        width = int(self.meta.get("input_width", 384))
        x = zscore(resize_for_segmentation(img, height, width))[None, None]
        prob = _sigmoid(self.run(x)[0, 0])
        prob = cv2.resize(prob, (w0, h0), interpolation=cv2.INTER_LINEAR)
        mask = largest_component(prob > threshold)
        return {"mask": mask, "biometry": head_biometry(mask, pixel_size_mm),
                "mask_fraction": float(mask.mean())}


def load_models(models_dir: str | Path) -> dict:
    """Charge les modèles disponibles dans models_dir (planes.onnx, hc18_unet.onnx)."""
    models_dir = Path(models_dir)
    loaded = {}
    for key, cls, name in (("planes", PlaneClassifier, "planes.onnx"),
                           ("head", HeadSegmenter, "hc18_unet.onnx")):
        path = models_dir / name
        if path.exists():
            loaded[key] = cls(path)
    return loaded
