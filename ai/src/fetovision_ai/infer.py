"""Analyse d'une échographie en ligne de commande avec les modèles ONNX exportés.

    python -m fetovision_ai.infer chemin/vers/image.png --pixel-size 0.12 --overlay resultat.png
    python -m fetovision_ai.infer coupe_abdominale.png --pixel-size 0.28    # avec abdomen_unet.onnx

Chaque modèle présent dans models/onnx est appliqué : plan, tête (PC, BIP, DFO), structures
cérébrales (cerveau, CSP, ventricules) et abdomen (PA, qualité de la coupe).
"""
from __future__ import annotations

import argparse
import json

from fetovision_core.clinical import format_ga, ga_from_ac, ga_from_hc
from fetovision_core.imaging import overlay_mask, read_grayscale, write_image
from fetovision_core.inference import load_models

from .paths import ONNX_DIR


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("image")
    p.add_argument("--pixel-size", type=float, default=None, help="taille d'un pixel en mm")
    p.add_argument("--models", default=str(ONNX_DIR))
    p.add_argument("--overlay", default=None, help="enregistre l'image annotée (PNG)")
    args = p.parse_args()

    models = load_models(args.models)
    if not models:
        raise SystemExit(f"Aucun modèle ONNX dans {args.models}. Entraînez puis exportez d'abord.")
    img = read_grayscale(args.image)
    result: dict = {}
    if "planes" in models:
        result["plan"] = models["planes"].predict(img)
    if "head" in models:
        seg = models["head"].predict(img, args.pixel_size)
        result["biometrie_tete"] = seg["biometry"]
        bio = seg["biometry"]
        if bio and bio["unit"] == "mm":
            result["age_gestationnel_pc"] = format_ga(ga_from_hc(bio["hc"]))
        if args.overlay:
            write_image(args.overlay, overlay_mask(img, seg["mask"], bio["ellipse"] if bio else None))
    if "structures" in models:
        result["structures"] = models["structures"].predict(img, args.pixel_size)["structures"]
    if "abdomen" in models:
        seg = models["abdomen"].predict(img, args.pixel_size)
        bio = seg["biometry"]
        result["biometrie_abdomen"] = {**bio, "qualite_coupe": seg["quality"]} if bio else None
        if bio and bio["unit"] == "mm":
            result["age_gestationnel_pa"] = format_ga(ga_from_ac(bio["ac"]))
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
