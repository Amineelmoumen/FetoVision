"""Analyse d'une échographie par les modèles ONNX (plan + biométrie céphalique)."""
from __future__ import annotations

import base64

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status
from starlette.concurrency import run_in_threadpool

from fetovision_core.clinical import format_ga, ga_from_hc
from fetovision_core.imaging import encode_png, overlay_mask

from ..config import settings
from ..security import current_user
from ..services import registry
from ..services.uploads import load_upload

router = APIRouter(prefix="/api", tags=["analyse"], dependencies=[Depends(current_user)])

NO_MODEL = ("Aucun modèle ONNX dans models/onnx. Entraînez puis exportez un modèle "
            "(README, section « Entraîner les modèles »), puis rechargez-les.")


def _analyze(img, pixel_size_mm: float | None, force_head: bool) -> dict:
    models = registry.get_models()
    result: dict = {"models_available": sorted(models), "pixel_size_mm": pixel_size_mm,
                    "image_size": {"height": int(img.shape[0]), "width": int(img.shape[1])},
                    "plane": None, "head": None, "overlay_png_base64": None, "warnings": []}
    if "planes" in models:
        result["plane"] = models["planes"].predict(img)
    if "head" not in models:
        return result
    plane = result["plane"]
    if plane is not None and plane["label"] != "Fetal brain" and not force_head:
        result["warnings"].append(
            f"Plan détecté : {plane['label_fr']}. La biométrie céphalique n'est calculée que sur "
            "un plan cérébral (cochez « forcer » pour l'imposer).")
        return result
    seg = models["head"].predict(img, pixel_size_mm)
    bio = seg["biometry"]
    if bio is None:
        result["warnings"].append("Tête fœtale non détectée sur cette image.")
    else:
        if bio["unit"] == "mm":
            bio["ga_weeks"] = ga_from_hc(bio["hc"])
            bio["ga_label"] = format_ga(bio["ga_weeks"])
        else:
            result["warnings"].append("Taille de pixel inconnue : mesures en pixels. Renseignez-la "
                                      "(mm/pixel) ou envoyez un fichier DICOM.")
        bio["model_version"] = models["head"].meta.get("exported_at")
    result["head"] = bio
    overlay = overlay_mask(img, seg["mask"], bio["ellipse"] if bio else None)
    result["overlay_png_base64"] = base64.b64encode(encode_png(overlay)).decode("ascii")
    return result


@router.post("/analyze")
async def analyze(file: UploadFile = File(...), pixel_size_mm: float | None = Form(None),
                  force_head: bool = Form(False)) -> dict:
    content = await file.read()
    if len(content) > settings.max_upload_mb * 1024 * 1024:
        raise HTTPException(status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                            f"Fichier trop volumineux (max {settings.max_upload_mb} Mo)")
    try:
        img, px_dicom = load_upload(content, file.filename)
    except ValueError as exc:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, str(exc)) from None
    if not registry.get_models():
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, NO_MODEL)
    if pixel_size_mm is not None and not 0 < pixel_size_mm < 5:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, "Taille de pixel invalide (mm)")
    return await run_in_threadpool(_analyze, img, pixel_size_mm or px_dicom, force_head)


@router.get("/models")
def list_models() -> dict:
    return registry.describe()


@router.post("/models/reload")
def reload_models() -> dict:
    registry.reload_models()
    return registry.describe()
