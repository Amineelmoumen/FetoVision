"""Détection d'objets avec YOLO (Ultralytics), entraînée from scratch.

Usage prévu : structures cérébrales et anomalies (M5), structures du plan sagittal du
premier trimestre (M6). Le réseau est construit depuis son fichier d'architecture
(`yolo26n.yaml`) : aucun poids n'est chargé et le garde-fou bloque tout téléchargement
de poids (y compris le test AMP d'Ultralytics, qui est alors simplement ignoré).

Exemples (environnement activé, depuis la racine du repo) :
    python -m fetovision_ai.train_detection data.yaml=chemin/vers/data.yaml
    python -m fetovision_ai.train_detection model.arch=yolo26s.yaml train.epochs=200
    python -m fetovision_ai.train_detection data.source=synthetic train.epochs=2   # test rapide

Licence : Ultralytics est sous AGPL-3.0 (usage académique sans restriction ; une
diffusion du logiciel imposerait de publier son code source).
"""
from __future__ import annotations

import argparse
import os

from .guard import enforce_from_scratch
from .paths import CONFIGS_DIR, PROCESSED_DIR, resolve
from .utils import load_config, resolve_num_workers, run_name, set_seed


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=str(CONFIGS_DIR / "yolo_detection.yaml"))
    p.add_argument("overrides", nargs="*", help="surcharges cle=valeur, ex. train.epochs=5")
    return p.parse_args()


def configure_mlflow(cfg: dict) -> None:
    """Branche le suivi MLflow intégré d'Ultralytics sur notre base SQLite (ou le coupe)."""
    from ultralytics import settings

    mcfg = cfg.get("mlflow", {}) or {}
    enabled = bool(mcfg.get("enabled", False))
    if enabled:
        db = resolve(mcfg.get("tracking_uri", "mlruns/mlflow.db"))
        db.parent.mkdir(parents=True, exist_ok=True)
        os.environ["MLFLOW_TRACKING_URI"] = f"sqlite:///{db.as_posix()}"
        os.environ["MLFLOW_EXPERIMENT_NAME"] = cfg.get("experiment", "detection-yolo")
        os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    if settings.get("mlflow") != enabled:
        settings.update({"mlflow": enabled})


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config, args.overrides)
    from ultralytics import YOLO  # importé avant le garde-fou pour qu'il soit protégé

    enforce_from_scratch()
    set_seed(int(cfg["seed"]))
    dcfg, mcfg, tcfg = cfg["data"], cfg["model"], cfg["train"]

    if dcfg["source"] == "synthetic":
        from .data.synthetic import make_synthetic_yolo_dataset

        data_yaml = make_synthetic_yolo_dataset(PROCESSED_DIR / "synthetic_yolo", size=max(128, int(tcfg["imgsz"])))
    else:
        data_yaml = resolve(dcfg["yaml"])
        if not data_yaml.exists():
            raise SystemExit(f"Fichier {data_yaml} introuvable : préparez d'abord le jeu au format YOLO.")

    configure_mlflow(cfg)
    arch = str(mcfg["arch"])
    if not arch.endswith((".yaml", ".yml")):
        raise SystemExit("model.arch doit être un fichier d'architecture .yaml (pas de poids .pt).")
    model = YOLO(arch)  # architecture seule : initialisation aléatoire
    device = cfg.get("device", "auto")
    name = run_name(arch.replace(".yaml", ""))
    model.train(
        data=str(data_yaml), epochs=int(tcfg["epochs"]), imgsz=int(tcfg["imgsz"]), batch=int(tcfg["batch"]),
        patience=int(tcfg.get("patience", 30)), workers=resolve_num_workers(tcfg.get("workers", "auto")),
        device=None if device == "auto" else device, amp=bool(tcfg.get("amp", True)),
        plots=bool(tcfg.get("plots", True)), seed=int(cfg["seed"]), deterministic=True, pretrained=False,
        project=str(resolve(cfg["output_dir"])), name=name, exist_ok=False, verbose=True,
    )
    out_dir = resolve(cfg["output_dir"]) / name
    print(f"\nTerminé. Poids entraînés from scratch : {out_dir / 'weights' / 'best.pt'}")


if __name__ == "__main__":
    main()
