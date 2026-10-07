"""Chemins du projet (indépendants du dossier depuis lequel on lance les scripts)."""
from __future__ import annotations

import os
from pathlib import Path


def project_root() -> Path:
    """Racine du repo : variable FETOVISION_ROOT, sinon recherche de pyproject.toml + ai/."""
    env = os.environ.get("FETOVISION_ROOT")
    if env:
        return Path(env).resolve()
    candidates = [Path.cwd(), *Path.cwd().parents, *Path(__file__).resolve().parents]
    for parent in candidates:
        if (parent / "pyproject.toml").exists() and (parent / "ai").is_dir():
            return parent
    return Path.cwd()


ROOT = project_root()
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = ROOT / "models"
ONNX_DIR = MODELS_DIR / "onnx"
CONFIGS_DIR = ROOT / "ai" / "configs"


def resolve(path: str | Path) -> Path:
    """Chemin absolu : les chemins relatifs sont résolus depuis la racine du repo."""
    p = Path(path)
    return p if p.is_absolute() else ROOT / p
