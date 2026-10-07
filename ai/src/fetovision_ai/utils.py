"""Utilitaires communs : configuration, graine aléatoire, device, journalisation."""
from __future__ import annotations

import json
import os
import platform
import random
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

from .paths import resolve


# ---------------------------------------------------------------------------
# Configuration YAML + surcharges en ligne de commande (ex. train.epochs=5)
# ---------------------------------------------------------------------------
def load_config(path: str | Path, overrides: list[str] | None = None) -> dict:
    with open(resolve(path), encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"Surcharge invalide '{item}' (format attendu : cle.sous_cle=valeur)")
        key, raw = item.split("=", 1)
        node = cfg
        parts = key.split(".")
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = yaml.safe_load(raw)
    return cfg


def save_json(obj: Any, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=str), encoding="utf-8")


def run_name(prefix: str) -> str:
    return f"{prefix}-{datetime.now():%Y%m%d-%H%M%S}"


# ---------------------------------------------------------------------------
# Reproductibilité et matériel
# ---------------------------------------------------------------------------
def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device(preference: str = "auto") -> torch.device:
    if preference != "auto":
        return torch.device(preference)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def resolve_num_workers(value: int | str | None) -> int:
    """'auto' -> nombre raisonnable de workers selon la machine (Windows : plus prudent)."""
    if isinstance(value, int):
        return value
    cpus = os.cpu_count() or 2
    limit = 4 if platform.system() == "Windows" else 8
    return max(0, min(limit, cpus - 1))


def count_parameters(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def describe_hardware(device: torch.device) -> str:
    if device.type == "cuda":
        props = torch.cuda.get_device_properties(device)
        return f"GPU {props.name} ({props.total_memory / 1024**3:.1f} Go)"
    return device.type.upper()


class AverageMeter:
    def __init__(self) -> None:
        self.total = 0.0
        self.count = 0

    def update(self, value: float, n: int = 1) -> None:
        self.total += value * n
        self.count += n

    @property
    def avg(self) -> float:
        return self.total / max(1, self.count)


def warmup_cosine(optimizer: torch.optim.Optimizer, warmup_steps: int, total_steps: int):
    """Échauffement linéaire puis décroissance cosinus du taux d'apprentissage."""
    import math

    def factor(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


# ---------------------------------------------------------------------------
# MLflow (facultatif) : suivi des expériences
# ---------------------------------------------------------------------------
class Tracker:
    """Petit wrapper MLflow (base SQLite locale) : ne bloque jamais l'entraînement.

    Interface web : mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db
    """

    def __init__(self, cfg: dict, run: str):
        self.active = False
        mcfg = cfg.get("mlflow", {}) or {}
        if not mcfg.get("enabled", False):
            return
        os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
        try:
            import mlflow

            uri = str(mcfg.get("tracking_uri", "mlruns/mlflow.db"))
            artifacts = resolve(mcfg.get("artifacts_dir", "mlruns/artifacts"))
            if "://" not in uri:  # chemin local -> base SQLite (le stockage fichier est obsolète)
                db = resolve(uri)
                db.parent.mkdir(parents=True, exist_ok=True)
                uri = f"sqlite:///{db.as_posix()}"
            mlflow.set_tracking_uri(uri)
            name = cfg.get("experiment", "fetovision")
            if mlflow.get_experiment_by_name(name) is None:
                artifacts.mkdir(parents=True, exist_ok=True)
                mlflow.create_experiment(name, artifact_location=(artifacts / name).as_uri())
            mlflow.set_experiment(name)
            mlflow.start_run(run_name=run)
            mlflow.log_params(_flatten(cfg))
            self.mlflow = mlflow
            self.active = True
        except Exception as exc:  # noqa: BLE001
            print(f"[MLflow] suivi désactivé ({exc.__class__.__name__}: {exc})")

    def log_metrics(self, metrics: dict, step: int | None = None) -> None:
        if self.active:
            self.mlflow.log_metrics({k: float(v) for k, v in metrics.items()}, step=step)

    def log_artifact(self, path: str | Path) -> None:
        if self.active:
            self.mlflow.log_artifact(str(path))

    def end(self) -> None:
        if self.active:
            self.mlflow.end_run()


def _flatten(d: dict, prefix: str = "") -> dict:
    out = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(_flatten(v, key + "."))
        else:
            out[key] = v
    return out
