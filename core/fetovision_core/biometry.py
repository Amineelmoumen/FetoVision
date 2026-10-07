"""Biométrie fœtale à partir d'un masque de segmentation.

Les mesures sont obtenues en ajustant une ellipse (moindres carrés, OpenCV)
sur le contour du masque, comme le fait l'échographiste avec l'outil
« ellipse » de l'appareil :

- PC / HC  (périmètre céphalique)   = périmètre de l'ellipse de la tête
- BIP / BPD (diamètre bipariétal)    ≈ petit axe de l'ellipse (approximation externe-externe)
- DFO / OFD (diamètre fronto-occipital) = grand axe de l'ellipse
- PA / AC  (périmètre abdominal)    = périmètre de l'ellipse de l'abdomen
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class EllipseFit:
    """Ellipse ajustée, en pixels de l'image d'origine."""

    center_x: float
    center_y: float
    width_px: float     # axe complet renvoyé par OpenCV (1re valeur)
    height_px: float    # axe complet renvoyé par OpenCV (2e valeur)
    angle_deg: float

    @property
    def semi_major(self) -> float:
        return max(self.width_px, self.height_px) / 2.0

    @property
    def semi_minor(self) -> float:
        return min(self.width_px, self.height_px) / 2.0

    @property
    def perimeter_px(self) -> float:
        return ellipse_perimeter(self.semi_major, self.semi_minor)

    def to_dict(self) -> dict:
        d = asdict(self)
        d.update(semi_major=self.semi_major, semi_minor=self.semi_minor,
                 perimeter_px=self.perimeter_px)
        return d


def ellipse_perimeter(a: float, b: float) -> float:
    """Périmètre d'une ellipse de demi-axes a et b (2e approximation de Ramanujan).

    Exacte pour un cercle et très précise pour les ellipses peu excentriques
    comme la tête ou l'abdomen fœtal.
    """
    if a <= 0 or b <= 0:
        return 0.0
    h = ((a - b) / (a + b)) ** 2
    return math.pi * (a + b) * (1 + 3 * h / (10 + math.sqrt(4 - 3 * h)))


def largest_component(mask: np.ndarray) -> np.ndarray:
    """Ne garde que la plus grande composante connexe (supprime les faux positifs isolés)."""
    m = (np.asarray(mask) > 0).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    if n <= 2:
        return m
    biggest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return (labels == biggest).astype(np.uint8)


def fit_ellipse(mask: np.ndarray, min_area_px: int = 50) -> EllipseFit | None:
    """Ajuste une ellipse sur le contour de la plus grande composante du masque."""
    m = largest_component(mask)
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)
    if len(contour) < 5 or cv2.contourArea(contour) < min_area_px:
        return None
    (cx, cy), (w, h), angle = cv2.fitEllipse(contour)
    return EllipseFit(float(cx), float(cy), float(w), float(h), float(angle))


def draw_ellipse(shape: tuple[int, int], fit: EllipseFit, filled: bool = True) -> np.ndarray:
    """Dessine l'ellipse (pleine par défaut) dans un masque uint8 0/1."""
    mask = np.zeros(shape[:2], dtype=np.uint8)
    box = ((fit.center_x, fit.center_y), (fit.width_px, fit.height_px), fit.angle_deg)
    cv2.ellipse(mask, box, 1, -1 if filled else 1)
    return mask


def mask_from_annotation(annotation: np.ndarray) -> np.ndarray:
    """HC18 : transforme le contour d'ellipse annoté (trait fin) en masque plein 0/1.

    On ajuste une ellipse sur tous les pixels du trait puis on la remplit :
    robuste même si le trait annoté présente de petites coupures.
    """
    ann = np.asarray(annotation)
    if ann.ndim == 3:
        ann = ann.max(axis=2)
    ys, xs = np.nonzero(ann > 0)
    if len(xs) < 5:
        return np.zeros(ann.shape[:2], dtype=np.uint8)
    pts = np.column_stack([xs, ys]).astype(np.float32)
    (cx, cy), (w, h), angle = cv2.fitEllipse(pts)
    return draw_ellipse(ann.shape, EllipseFit(cx, cy, w, h, angle), filled=True)


def head_biometry(mask: np.ndarray, pixel_size_mm: float | None = None) -> dict | None:
    """PC (HC), BIP (BPD, approx.) et DFO (OFD) à partir du masque de la tête.

    Sans taille de pixel, les valeurs sont renvoyées en pixels (unit = "px").
    """
    fit = fit_ellipse(mask)
    if fit is None:
        return None
    s = float(pixel_size_mm) if pixel_size_mm else 1.0
    return {
        "unit": "mm" if pixel_size_mm else "px",
        "hc": fit.perimeter_px * s,
        "bpd": 2 * fit.semi_minor * s,
        "ofd": 2 * fit.semi_major * s,
        "ellipse": fit.to_dict(),
    }


def abdominal_biometry(mask: np.ndarray, pixel_size_mm: float | None = None) -> dict | None:
    """PA (AC) à partir du masque de l'abdomen fœtal."""
    fit = fit_ellipse(mask)
    if fit is None:
        return None
    s = float(pixel_size_mm) if pixel_size_mm else 1.0
    return {"unit": "mm" if pixel_size_mm else "px", "ac": fit.perimeter_px * s,
            "ellipse": fit.to_dict()}
