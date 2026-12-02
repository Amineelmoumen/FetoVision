"""Chargement paresseux des modèles ONNX (rechargeables sans redémarrer l'API)."""
from __future__ import annotations

import threading
from pathlib import Path

from fetovision_core.inference import load_models

from ..config import settings

_lock = threading.Lock()
_cache: dict | None = None
_cache_dir: Path | None = None


def get_models() -> dict:
    global _cache, _cache_dir
    with _lock:
        if _cache is None or _cache_dir != Path(settings.models_dir):
            _cache_dir = Path(settings.models_dir)
            _cache = load_models(_cache_dir) if _cache_dir.exists() else {}
        return _cache


def reload_models() -> dict:
    global _cache
    with _lock:
        _cache = None
    return get_models()


MODULES = {"planes": "M1", "head": "M2", "structures": "M2, M5", "abdomen": "M3"}


def describe() -> dict:
    """Modèles chargés : fichier, architecture, date d'export, métriques de validation, classes."""
    models = get_models()
    return {key: {"file": str(m.path.name), "module": MODULES.get(key), "task": m.meta.get("task"),
                  "model_name": m.meta.get("model_name"), "exported_at": m.meta.get("exported_at"),
                  "metrics": m.meta.get("metrics", {}), "classes": m.meta.get("classes"),
                  "trained_from_scratch": m.meta.get("trained_from_scratch")}
            for key, m in models.items()}
