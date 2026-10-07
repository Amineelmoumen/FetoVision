"""Lecture des images envoyées : PNG/JPG/BMP/TIFF ou DICOM (taille de pixel extraite si présente)."""
from __future__ import annotations

import io

import cv2
import numpy as np

from fetovision_core.imaging import decode_grayscale, to_uint8


def is_dicom(content: bytes, filename: str | None) -> bool:
    return (filename or "").lower().endswith((".dcm", ".dicom")) or content[128:132] == b"DICM"


def dicom_pixel_size_mm(ds) -> float | None:
    """Taille de pixel (mm) : régions ultrasons (PhysicalDeltaX en cm) sinon PixelSpacing (mm)."""
    regions = getattr(ds, "SequenceOfUltrasoundRegions", None)
    if regions:
        region = regions[0]
        delta = getattr(region, "PhysicalDeltaX", None)
        unit = getattr(region, "PhysicalUnitsXDirection", None)
        if delta and unit == 3:  # 3 = centimètres
            return float(delta) * 10.0
    spacing = getattr(ds, "PixelSpacing", None)
    if spacing:
        return float(spacing[1])
    return None


def load_upload(content: bytes, filename: str | None) -> tuple[np.ndarray, float | None]:
    """Renvoie (image uint8 en niveaux de gris, taille de pixel en mm ou None)."""
    if not is_dicom(content, filename):
        return decode_grayscale(content), None
    import pydicom

    try:
        ds = pydicom.dcmread(io.BytesIO(content))
        arr = ds.pixel_array
    except Exception as exc:  # noqa: BLE001
        raise ValueError(f"DICOM illisible ({exc}). Exportez l'image en PNG.") from exc
    if arr.ndim == 4:                       # cine : (images, H, W, canaux)
        arr = arr[0]
    if arr.ndim == 3:
        if arr.shape[-1] in (3, 4) and getattr(ds, "SamplesPerPixel", 1) > 1:
            arr = cv2.cvtColor(to_uint8(arr[..., :3]), cv2.COLOR_RGB2GRAY)
        else:                               # plusieurs images en niveaux de gris
            arr = arr[0]
    img = to_uint8(arr)
    if getattr(ds, "PhotometricInterpretation", "") == "MONOCHROME1":
        img = 255 - img
    return img, dicom_pixel_size_mm(ds)
