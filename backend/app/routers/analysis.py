"""Analyse d'une échographie par les modèles ONNX : plan, tête (+ structures cérébrales), abdomen.

Ce qui est mesuré dépend de la cible :
- « auto » (défaut) : selon le plan reconnu par M1 (cerveau -> tête, abdomen -> abdomen) ;
- « tete » ou « abdomen » : imposé par le praticien (le plan reconnu reste affiché).

Chaque analyse est chronométrée par étape (timings_ms : décodage, plans, segmentation, rendu)
et journalisée (plan, confiance, durée) pour le tableau de bord.
"""
from __future__ import annotations

import base64
import time

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status
from sqlalchemy.orm import Session
from starlette.concurrency import run_in_threadpool

from fetovision_core.clinical import format_ga, ga_from_ac, ga_from_hc
from fetovision_core.imaging import OVERLAY_COLORS, encode_png, hex_color, overlay_labels, overlay_mask

from ..config import settings
from ..database import get_db
from ..models import AnalysisLog
from ..security import Account, current_user, require_admin
from ..services import audit, registry
from ..services.uploads import load_upload

router = APIRouter(prefix="/api", tags=["analyse"], dependencies=[Depends(current_user)])

NO_MODEL = ("Aucun modèle ONNX dans models/onnx. Entraînez puis exportez un modèle "
            "(README, section « Entraîner les modèles »), puis rechargez-les.")
TARGETS = ("auto", "tete", "abdomen")
TARGET_OF_PLANE = {"Fetal brain": "tete", "Fetal abdomen": "abdomen"}
MISSING = {
    "tete": "Modèle de la tête absent (hc18_unet.onnx) : entraînez-le (ai/configs/hc18_segmentation.yaml) "
            "puis exportez-le.",
    "abdomen": "Modèle de l'abdomen absent (abdomen_unet.onnx) : entraînez-le "
               "(ai/configs/acouslic_segmentation.yaml) puis exportez-le.",
}
NO_PIXEL = ("Taille de pixel inconnue : mesures en pixels. Renseignez-la (mm/pixel) ou envoyez un "
            "fichier DICOM.")


def _png(img) -> str:
    return base64.b64encode(encode_png(img)).decode("ascii")


def _resolve_target(requested: str, plane: dict | None, models: dict) -> str | None:
    if requested in ("tete", "abdomen"):
        return requested
    if plane is None:  # pas de classifieur de plans : le seul modèle de mesure disponible
        return "tete" if "head" in models else "abdomen" if "abdomen" in models else None
    return TARGET_OF_PLANE.get(plane["label"])


def _version(model) -> str | None:
    return model.meta.get("exported_at")


def _measure_head(models: dict, img, pixel_size_mm: float | None, result: dict, layers: dict) -> None:
    seg = models["head"].predict(img, pixel_size_mm)
    bio = seg["biometry"]
    if bio is None:
        result["warnings"].append("Tête fœtale non détectée sur cette image.")
    else:
        if bio["unit"] == "mm":
            bio["ga_weeks"] = ga_from_hc(bio["hc"])
            bio["ga_label"] = format_ga(bio["ga_weeks"])
        bio["model_version"] = _version(models["head"])
    result["head"] = bio
    layers["contour"] = (seg["mask"], bio["ellipse"] if bio else None, OVERLAY_COLORS["tete"])
    result["legend"].append({"label": "Tête (contour du modèle)", "color": hex_color(OVERLAY_COLORS["tete"])})


def _measure_structures(models: dict, img, pixel_size_mm: float | None, result: dict, layers: dict) -> None:
    model = models["structures"]
    seg = model.predict(img, pixel_size_mm)
    colors = {k: OVERLAY_COLORS.get(name, (200, 200, 200)) for k, name in enumerate(model.classes) if k}
    layers["structures"] = (seg["labels"], colors)
    result["structures"] = {"items": seg["structures"], "model_version": _version(model)}
    for name, info in seg["structures"].items():
        result["legend"].append({"label": info["label_fr"], "color": hex_color(OVERLAY_COLORS.get(name, (200,) * 3))})


def _measure_abdomen(models: dict, img, pixel_size_mm: float | None, result: dict, layers: dict) -> None:
    seg = models["abdomen"].predict(img, pixel_size_mm)
    bio = seg["biometry"]
    if bio is None:
        result["warnings"].append("Abdomen fœtal non détecté sur cette image.")
    else:
        if bio["unit"] == "mm":
            bio["ga_weeks"] = ga_from_ac(bio["ac"])
            bio["ga_label"] = format_ga(bio["ga_weeks"])
        bio.update(quality=seg["quality"], optimal_fraction=seg["optimal_fraction"],
                   model_version=_version(models["abdomen"]))
        if seg["quality"] == "sous-optimale":
            result["warnings"].append("Coupe abdominale jugée sous-optimale par le modèle : le PA est donné à titre "
                                      "indicatif, préférez une coupe avec l'estomac et la veine ombilicale.")
    result["abdomen"] = bio
    layers["contour"] = (seg["mask"], bio["ellipse"] if bio else None, OVERLAY_COLORS["abdomen"])
    result["legend"].append({"label": "Abdomen (contour du modèle)", "color": hex_color(OVERLAY_COLORS["abdomen"])})


def _render(img, layers: dict, result: dict) -> None:
    """Calques séparés (contour, structures) et leur superposition, en PNG encodé en base64."""
    if "structures" in layers:
        labels, colors = layers["structures"]
        structures = overlay_labels(img, labels, colors)
        result["overlays"]["structures"] = _png(structures)
    if "contour" in layers:
        mask, ellipse, color = layers["contour"]
        result["overlays"]["contour"] = _png(overlay_mask(img, mask, ellipse, color=color[::-1]))
        if ellipse:
            result["legend"].append({"label": "Ellipse de mesure", "color": hex_color(OVERLAY_COLORS["ellipse"])})
    if "structures" in layers and "contour" in layers:
        mask, ellipse, color = layers["contour"]
        result["overlays"]["ensemble"] = _png(overlay_mask(structures, mask, ellipse, color=color[::-1], alpha=0.15))
    result["overlay_png_base64"] = (result["overlays"].get("ensemble") or result["overlays"].get("contour")
                                    or result["overlays"].get("structures"))


def _ms(start: float) -> float:
    return round((time.perf_counter() - start) * 1000, 1)


def _analyze(img, pixel_size_mm: float | None, target: str) -> dict:
    models = registry.get_models()
    result: dict = {"models_available": sorted(models), "pixel_size_mm": pixel_size_mm,
                    "image_size": {"height": int(img.shape[0]), "width": int(img.shape[1])},
                    "requested_target": target, "target": None, "plane": None, "head": None, "structures": None,
                    "abdomen": None, "overlay_png_base64": None, "overlays": {}, "legend": [], "warnings": [],
                    "timings_ms": {}}
    timings = result["timings_ms"]
    start = time.perf_counter()
    if "planes" in models:
        result["plane"] = models["planes"].predict(img)
        timings["planes"] = _ms(start)
    plane = result["plane"]
    resolved = _resolve_target(target, plane, models)
    result["target"] = resolved
    if resolved is None:
        if plane is not None:
            result["warnings"].append(
                f"Plan détecté : {plane['label_fr']}. Aucune mesure automatique sur ce plan : choisissez « Tête » "
                "ou « Abdomen » pour l'imposer.")
        return result
    if plane is not None and target != "auto" and TARGET_OF_PLANE.get(plane["label"]) != resolved:
        what = "de la tête" if resolved == "tete" else "de l'abdomen"
        result["warnings"].append(f"Plan détecté : {plane['label_fr']}. Mesure {what} imposée : vérifiez que la "
                                  "coupe convient.")
    layers: dict = {}
    start = time.perf_counter()
    if resolved == "tete":
        if "head" in models:
            _measure_head(models, img, pixel_size_mm, result, layers)
        else:
            result["warnings"].append(MISSING["tete"])
        if "structures" in models:
            _measure_structures(models, img, pixel_size_mm, result, layers)
    elif "abdomen" in models:
        _measure_abdomen(models, img, pixel_size_mm, result, layers)
    else:
        result["warnings"].append(MISSING["abdomen"])
    timings["segmentation"] = _ms(start)
    measured = (result["head"] or result["abdomen"] or {})
    if measured.get("unit") == "px":
        result["warnings"].append(NO_PIXEL)
    if layers:
        start = time.perf_counter()
        _render(img, layers, result)
        timings["render"] = _ms(start)
    return result


def _log(db: Session, user: Account, result: dict, target: str) -> None:
    """Journal de l'analyse pour le tableau de bord (jamais l'image ni les mesures nominatives)."""
    plane = result.get("plane") or {}
    measured = result.get("head") or result.get("abdomen") or {}
    db.add(AnalysisLog(actor=user.email, requested_target=target, target=result.get("target"),
                       plane=plane.get("label"), plane_confidence=plane.get("confidence"),
                       models=",".join(result.get("models_available", [])), measured=bool(measured),
                       unit=measured.get("unit"), warnings=len(result.get("warnings", [])),
                       duration_ms=result["timings_ms"]["total"], timings=result["timings_ms"]))
    db.commit()


@router.post("/analyze")
async def analyze(file: UploadFile = File(...), pixel_size_mm: float | None = Form(None),
                  target: str = Form("auto"), force_head: bool = Form(False),
                  user: Account = Depends(current_user), db: Session = Depends(get_db)) -> dict:
    """`target` : auto (selon le plan), tete ou abdomen. `force_head` (ancien nom) vaut target=tete."""
    started = time.perf_counter()
    content = await file.read()
    if len(content) > settings.max_upload_mb * 1024 * 1024:
        raise HTTPException(status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                            f"Fichier trop volumineux (max {settings.max_upload_mb} Mo)")
    if target not in TARGETS:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, f"Cible inconnue : {target} (choix : {TARGETS})")
    try:
        decode_start = time.perf_counter()
        img, px_dicom = load_upload(content, file.filename)
        decode_ms = _ms(decode_start)
    except ValueError as exc:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, str(exc)) from None
    if not registry.get_models():
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, NO_MODEL)
    if pixel_size_mm is not None and not 0 < pixel_size_mm < 5:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, "Taille de pixel invalide (mm)")
    if force_head and target == "auto":
        target = "tete"
    result = await run_in_threadpool(_analyze, img, pixel_size_mm or px_dicom, target)
    result["timings_ms"] = {"decode": decode_ms, **result["timings_ms"], "total": _ms(started)}
    await run_in_threadpool(_log, db, user, result, target)
    return result


@router.get("/models")
def list_models() -> dict:
    return registry.describe()


@router.post("/models/reload")
def reload_models(user: Account = Depends(require_admin), db: Session = Depends(get_db)) -> dict:
    """Recharge les modèles de models/onnx sans redémarrer l'API (administrateurs)."""
    registry.reload_models()
    described = registry.describe()
    audit.record(db, user.email, "modeles.rechargement", "models", None, ", ".join(sorted(described)) or "aucun")
    db.commit()
    return described
