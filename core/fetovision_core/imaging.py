"""Lecture et prétraitement des images d'échographie (numpy + OpenCV).

Ces fonctions sont utilisées à l'entraînement ET à l'inférence : toute
modification ici change le comportement des deux côtés, c'est voulu.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


def read_grayscale(path: str | Path) -> np.ndarray:
    """Lit une image en niveaux de gris (uint8, HxW).

    Utilise np.fromfile + cv2.imdecode pour supporter les chemins Windows
    contenant des accents ou des espaces (cv2.imread échoue sur ces chemins).
    """
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError(f"Image illisible : {path}")
    return img


def decode_grayscale(content: bytes) -> np.ndarray:
    """Décode une image (PNG, JPG, BMP...) reçue en octets, en niveaux de gris."""
    img = cv2.imdecode(np.frombuffer(content, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError("Format d'image non reconnu (PNG, JPG, BMP ou TIFF attendus).")
    return img


def write_image(path: str | Path, img: np.ndarray) -> None:
    """Écrit une image en gérant les chemins Windows non ASCII."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(path.suffix or ".png", img)
    if not ok:
        raise ValueError(f"Encodage impossible : {path}")
    buf.tofile(str(path))


def to_uint8(img: np.ndarray) -> np.ndarray:
    """Convertit n'importe quelle image (16 bits, float...) en uint8 0-255."""
    if img.dtype == np.uint8:
        return img
    img = img.astype(np.float32)
    lo, hi = float(img.min()), float(img.max())
    if hi - lo < 1e-6:
        return np.zeros(img.shape, dtype=np.uint8)
    return ((img - lo) / (hi - lo) * 255.0).round().astype(np.uint8)


def letterbox_square(img: np.ndarray, size: int) -> np.ndarray:
    """Redimensionne en conservant le ratio puis complète en carré (bandes noires)."""
    h, w = img.shape[:2]
    scale = size / max(h, w)
    nh, nw = max(1, round(h * scale)), max(1, round(w * scale))
    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    resized = cv2.resize(img, (nw, nh), interpolation=interp)
    out = np.zeros((size, size), dtype=img.dtype)
    top, left = (size - nh) // 2, (size - nw) // 2
    out[top:top + nh, left:left + nw] = resized
    return out


def resize_for_segmentation(img: np.ndarray, height: int, width: int) -> np.ndarray:
    """Redimensionnement utilisé pour la segmentation (le masque prédit est ensuite
    ramené à la taille d'origine, ce qui annule la déformation)."""
    return cv2.resize(img, (width, height), interpolation=cv2.INTER_AREA)


def zscore(img: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Standardisation par image (moyenne 0, écart-type 1), en float32.

    Choisie plutôt qu'une moyenne/écart-type globaux : plus robuste aux
    différences entre échographes (jeu africain, autres cliniques).
    """
    x = img.astype(np.float32)
    if x.max() > 1.0:
        x = x / 255.0
    return (x - x.mean()) / (x.std() + eps)


def overlay_mask(img: np.ndarray, mask: np.ndarray, ellipse: dict | None = None,
                 color: tuple[int, int, int] = (60, 200, 255), alpha: float = 0.35) -> np.ndarray:
    """Superpose le masque (teinte) et l'ellipse ajustée (trait) sur l'image. Renvoie du BGR."""
    base = cv2.cvtColor(to_uint8(img), cv2.COLOR_GRAY2BGR) if img.ndim == 2 else img.copy()
    m = np.asarray(mask) > 0
    if m.any():
        tint = np.zeros_like(base)
        tint[:] = color
        base[m] = (base[m] * (1 - alpha) + tint[m] * alpha).astype(np.uint8)
    if ellipse:
        box = ((ellipse["center_x"], ellipse["center_y"]),
               (ellipse["width_px"], ellipse["height_px"]), ellipse["angle_deg"])
        cv2.ellipse(base, box, (0, 255, 120), 2, cv2.LINE_AA)
    return base


# Couleurs des superpositions (RVB) : reprises telles quelles dans la légende de l'interface
OVERLAY_COLORS = {
    "tete": (255, 200, 60),          # contour de la tête : teinte orangée
    "abdomen": (60, 170, 255),       # abdomen : bleu
    "ellipse": (120, 255, 0),        # ellipse ajustée (mesure) : vert
    "cerveau": (0, 200, 190),        # structures cérébrales
    "csp": (230, 60, 180),
    "ventricules": (255, 210, 0),
}


def bgr(rgb: tuple[int, int, int]) -> tuple[int, int, int]:
    return rgb[2], rgb[1], rgb[0]


def hex_color(rgb: tuple[int, int, int]) -> str:
    return "#{:02x}{:02x}{:02x}".format(*rgb)


def overlay_labels(img: np.ndarray, labels: np.ndarray, colors: dict[int, tuple[int, int, int]],
                   alpha: float = 0.45) -> np.ndarray:
    """Teinte chaque classe de la carte d'étiquettes (couleurs RVB par classe). Renvoie du BGR."""
    base = cv2.cvtColor(to_uint8(img), cv2.COLOR_GRAY2BGR) if img.ndim == 2 else img.copy()
    for label, rgb in colors.items():
        m = np.asarray(labels) == label
        if m.any():
            tint = np.array(bgr(rgb), dtype=np.float32)
            base[m] = (base[m] * (1 - alpha) + tint * alpha).astype(np.uint8)
            contours, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(base, contours, -1, bgr(rgb), 1, cv2.LINE_AA)
    return base


def encode_png(img: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        raise ValueError("Encodage PNG impossible")
    return buf.tobytes()
