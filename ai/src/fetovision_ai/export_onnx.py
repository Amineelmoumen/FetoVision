"""Export d'un checkpoint (.pt) vers ONNX pour le backend, avec vérification numérique.

    python -m fetovision_ai.export_onnx models/planes/<run>/best.pt
    python -m fetovision_ai.export_onnx models/hc18/<run>/best.pt

Produit models/onnx/planes.onnx (+ .json) ou models/onnx/hc18_unet.onnx (+ .json).
Le fichier .json décrit le prétraitement : le backend le lit pour reproduire
exactement celui de l'entraînement.
"""
from __future__ import annotations

import argparse
import inspect
import warnings
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from .models import build_classifier, build_segmenter
from .paths import ONNX_DIR, resolve
from .utils import save_json

OUTPUT_NAMES = {"planes": "planes", "hc18": "hc18_unet"}


def load_checkpoint(path: str | Path) -> tuple[torch.nn.Module, dict]:
    ckpt = torch.load(resolve(path), map_location="cpu", weights_only=True)
    if ckpt.get("trained_from_scratch") is not True:
        raise ValueError("Checkpoint refusé : provenance from scratch non déclarée par l'entraînement.")
    if ckpt["task"] == "planes":
        model = build_classifier(ckpt["model_name"], **ckpt["model_kwargs"])
    elif ckpt["task"] == "hc18":
        model = build_segmenter(ckpt["model_name"], **ckpt["model_kwargs"])
    else:
        raise ValueError(f"Tâche inconnue dans le checkpoint : {ckpt['task']}")
    model.load_state_dict(ckpt["state_dict"])
    return model.eval(), ckpt


def _torch_to_onnx(model: torch.nn.Module, dummy: torch.Tensor, path: Path, opset: int) -> str:
    """Nouvel exporteur (torch.export + onnxscript), repli sur l'ancien exporteur TorchScript."""
    try:
        import onnxscript  # noqa: F401  (requis par le nouvel exporteur)

        program = torch.onnx.export(model, (dummy,), dynamo=True, input_names=["image"],
                                    output_names=["logits"], verbose=False,
                                    opset_version=opset,
                                    dynamic_shapes=({0: torch.export.Dim("batch")},))
        program.save(str(path), external_data=False)
        return "torch.export"
    except Exception as exc:  # noqa: BLE001
        print(f"[export] nouvel exporteur indisponible ({exc.__class__.__name__}) : repli TorchScript")
    kwargs = dict(input_names=["image"], output_names=["logits"], opset_version=opset,
                  dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}})
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        kwargs["dynamo"] = False
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        torch.onnx.export(model, (dummy,), str(path), **kwargs)
    return "torchscript"


def export(checkpoint: str | Path, out_dir: str | Path = ONNX_DIR, opset: int = 17) -> Path:
    model, ckpt = load_checkpoint(checkpoint)
    task = ckpt["task"]
    if task == "planes":
        s = int(ckpt["input_size"])
        shape = (1, s, s)
    else:
        shape = (1, int(ckpt["input_height"]), int(ckpt["input_width"]))
    dummy = torch.randn(2, *shape)  # lot de 2 : la dimension « batch » reste dynamique

    out_dir = resolve(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = out_dir / f"{OUTPUT_NAMES[task]}.onnx"
    import onnxruntime as ort

    # Un export refusé ne doit pas écraser un modèle déjà utilisable par l'API.
    with TemporaryDirectory(prefix=".export-", dir=out_dir) as tmp:
        staged = Path(tmp) / onnx_path.name
        exporter = _torch_to_onnx(model, dummy, staged, opset)
        session = ort.InferenceSession(str(staged), providers=["CPUExecutionProvider"])
        max_diff = 0.0
        for batch_size in (1, 3):
            check = torch.randn(batch_size, *shape)
            with torch.no_grad():
                ref = model(check).numpy()
            got = session.run(None, {"image": check.numpy()})[0]
            if got.shape != ref.shape or not np.isfinite(ref).all() or not np.isfinite(got).all():
                raise ValueError("Export ONNX refusé : forme incorrecte ou valeurs non finies.")
            diff = float(np.abs(ref - got).max())
            if diff >= 1e-3:
                raise ValueError(f"Export ONNX refusé : écart PyTorch/ONNX {diff:.2e} >= 1e-3.")
            max_diff = max(max_diff, diff)
        del session  # libère le fichier avant son déplacement, notamment sous Windows

        meta = {
            "task": task, "model_name": ckpt["model_name"], "trained_from_scratch": True,
            "normalization": ckpt.get("normalization", "zscore_per_image"),
            "metrics": ckpt.get("metrics", {}), "epoch": ckpt.get("epoch"),
            "source_checkpoint": str(resolve(checkpoint)), "exported_at": datetime.now().isoformat(timespec="seconds"),
            "exporter": exporter, "max_abs_diff_vs_torch": max_diff,
        }
        if task == "planes":
            meta.update(classes=ckpt["classes"], input_size=int(ckpt["input_size"]),
                        preprocess=ckpt.get("preprocess", "letterbox_square"))
        else:
            meta.update(input_height=int(ckpt["input_height"]), input_width=int(ckpt["input_width"]),
                        threshold=0.5)
        save_json(meta, staged.with_suffix(".json"))
        staged.replace(onnx_path)
        staged.with_suffix(".json").replace(onnx_path.with_suffix(".json"))
    print(f"Export {task} -> {onnx_path}  | écart max torch/onnx = {max_diff:.2e} [OK]")
    return onnx_path


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("checkpoint", help="chemin du best.pt")
    p.add_argument("--out", default=str(ONNX_DIR), help="dossier de sortie (défaut : models/onnx)")
    p.add_argument("--opset", type=int, default=17)
    args = p.parse_args()
    export(args.checkpoint, args.out, args.opset)


if __name__ == "__main__":
    main()
