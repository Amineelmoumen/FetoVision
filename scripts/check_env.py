"""Vérifie que l'environnement FetoVision est prêt (versions, GPU, garde-fou, données).

    python scripts/check_env.py                      # affiche le rapport
    python scripts/check_env.py --report logs/check_env.txt
"""
from __future__ import annotations

import argparse
import importlib
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")  # MONAI importe MLflow : messages superflus
lines: list[str] = []
problems: list[str] = []


def out(msg: str = "") -> None:
    print(msg)
    lines.append(msg)


def version_of(module: str) -> str | None:
    try:
        mod = importlib.import_module(module)
        return getattr(mod, "__version__", "ok")
    except Exception as exc:  # noqa: BLE001
        return None if isinstance(exc, ImportError) else f"ERREUR {exc}"


def tool_version(cmd: list[str]) -> str | None:
    exe = shutil.which(cmd[0])
    if not exe:
        return None
    try:
        res = subprocess.run([exe, *cmd[1:]], capture_output=True, text=True, timeout=20)
        return (res.stdout or res.stderr).strip().splitlines()[0]
    except Exception:  # noqa: BLE001
        return None


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--report", default=None)
    args = p.parse_args()

    out("=" * 64)
    out(" FetoVision - vérification de l'environnement")
    out("=" * 64)
    out(f"Python      : {sys.version.split()[0]}  ({sys.executable})")
    out(f"Système     : {platform.system()} {platform.release()} ({platform.machine()})")
    out(f"Racine      : {ROOT}")
    in_venv = sys.prefix != getattr(sys, "base_prefix", sys.prefix)
    out(f"Venv actif  : {'oui' if in_venv else 'NON (activez .venv)'}")
    if not in_venv:
        problems.append("environnement virtuel non activé")

    out("\n-- Paquets Python")
    essentials = ["torch", "torchvision", "monai", "nnunetv2", "cv2", "numpy", "pandas", "sklearn",
                  "onnx", "onnxruntime", "fastapi", "sqlalchemy", "reportlab", "streamlit", "altair", "httpx",
                  "fetovision_core", "fetovision_ai"]
    optional = ["mlflow", "dvc", "pydicom", "SimpleITK", "pytorch_grad_cam", "torchmetrics", "jupyterlab"]
    for name in essentials + optional:
        v = version_of(name)
        flag = "OK " if v and not str(v).startswith("ERREUR") else ("-- " if name in optional else "!! ")
        out(f"  {flag}{name:18s} {v or 'absent'}")
        if flag == "!! ":
            problems.append(f"paquet manquant : {name}")

    out("\n-- GPU / accélération")
    try:
        import torch

        out(f"  torch {torch.__version__} | CUDA compilé : {torch.version.cuda or 'non (build CPU)'}")
        if torch.cuda.is_available():
            for i in range(torch.cuda.device_count()):
                props = torch.cuda.get_device_properties(i)
                out(f"  GPU {i} : {props.name} | {props.total_memory / 1024**3:.1f} Go | "
                    f"capacité {props.major}.{props.minor}")
            out(f"  cuDNN : {torch.backends.cudnn.version()}")
            x = torch.randn(2048, 2048, device="cuda")
            torch.cuda.synchronize()
            t0 = time.time()
            for _ in range(20):
                x @ x
            torch.cuda.synchronize()
            tflops = 20 * 2 * 2048**3 / (time.time() - t0) / 1e12
            out(f"  Test matmul GPU : OK ({tflops:.1f} TFLOPS fp32)")
        elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            out("  Apple MPS disponible")
        else:
            out("  Pas de GPU utilisable : entraînement sur CPU (lent, OK pour les tests).")
            nvsmi = tool_version(["nvidia-smi"])
            if nvsmi:
                problems.append("nvidia-smi présent mais torch ne voit pas le GPU (relancer le setup)")
    except Exception as exc:  # noqa: BLE001
        out(f"  !! torch inutilisable : {exc}")
        problems.append("torch inutilisable")

    out("\n-- Règle « from scratch »")
    try:
        import torchvision

        from fetovision_ai.guard import PretrainedWeightsForbidden, enforce_from_scratch

        enforce_from_scratch()
        try:
            torchvision.models.resnet18(weights="IMAGENET1K_V1")
            out("  !! le garde-fou n'a pas bloqué les poids pré-entraînés")
            problems.append("garde-fou inactif")
        except PretrainedWeightsForbidden:
            out("  OK téléchargement de poids pré-entraînés bloqué")
    except Exception as exc:  # noqa: BLE001
        out(f"  !! test impossible : {exc}")
        problems.append("garde-fou non testable")

    out("\n-- nnU-Net")
    for var in ("nnUNet_raw", "nnUNet_preprocessed", "nnUNet_results"):
        val = os.environ.get(var)
        out(f"  {var:20s} {val or 'non défini (ouvrez un nouveau terminal après le setup)'}")

    out("\n-- Données (data/raw : jeux complets, data/sample : échantillon versionné)")
    for name, rel, how in (("HC18", "data/raw/hc18", "hc18"), ("FETAL_PLANES_DB", "data/raw/fetal_planes_db", "planes"),
                           ("Afrique", "data/raw/africa", "africa"), ("ACOUSLIC-AI", "data/raw/acouslic", "acouslic"),
                           ("HC18 V2", "data/raw/hc18_v2", "hc18_v2"),
                           ("Structures", "data/raw/hc18_structures", "hc18_structures"),
                           ("ACOUSLIC 2D", "data/raw/acouslic_2d", "acouslic_2d")):
        ready = (ROOT / rel / ".complete").exists()
        out(f"  {'OK ' if ready else '-- '}{name:16s} "
            f"{'prêt' if ready else f'absent (scripts/download_data.py {how})'}")
    sample = sorted((ROOT / "data" / "sample").rglob("*.png"))
    out(f"  {'OK ' if sample else '!! '}{'échantillon':16s} {len(sample)} images dans data/sample")
    if not sample:
        problems.append("échantillon data/sample absent (git pull, ou scripts/build_data_sample.py)")

    out("\n-- Modèles exportés (models/onnx)")
    for name in ("planes.onnx", "hc18_unet.onnx", "structures_unet.onnx", "abdomen_unet.onnx"):
        exists = (ROOT / "models" / "onnx" / name).exists()
        out(f"  {'OK ' if exists else '-- '}{name:20s} {'présent' if exists else 'pas encore entraîné'}")

    out("\n-- Outils")
    for label, cmd in (("git", ["git", "--version"]), ("docker", ["docker", "--version"]),
                       ("nvidia-smi", ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"])):
        v = tool_version(cmd)
        out(f"  {'OK ' if v else '-- '}{label:11s} {v or 'absent'}")

    out("\n" + "=" * 64)
    if problems:
        out("RÉSULTAT : À CORRIGER")
        for pb in problems:
            out(f"  - {pb}")
    else:
        out("RÉSULTAT : ENVIRONNEMENT PRÊT")
    out("=" * 64)

    if args.report:
        report = Path(args.report)
        report.parent.mkdir(parents=True, exist_ok=True)
        report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
