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


def describe() -> dict:
    models = get_models()
    return {key: {"file": str(m.path.name), "model_name": m.meta.get("model_name"),
                  "exported_at": m.meta.get("exported_at"), "metrics": m.meta.get("metrics", {})}
            for key, m in models.items()}
