"""Entraînement du classifieur de plans échographiques, from scratch.

Exemples (environnement activé, depuis la racine du repo) :
    python -m fetovision_ai.train_classifier
    python -m fetovision_ai.train_classifier model.name=fetonet train.epochs=30
    python -m fetovision_ai.train_classifier data.source=synthetic train.epochs=2   # test rapide

Sorties : models/planes/<modele>-<date>/ (best.pt, history.json, results.json, matrices de confusion)
"""
from __future__ import annotations

import argparse
import contextlib
import time

import numpy as np
import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader, WeightedRandomSampler

from .data.planes import (PLANE_CLASSES, PlanesDataset, class_weights, load_africa,
                          load_fetal_planes_db, patient_split)
from .data.synthetic import SyntheticPlanesDataset
from .data.transforms import ClassificationTransform
from .guard import enforce_from_scratch
from .metrics import classification_summary, save_confusion_matrix
from .models import build_classifier
from .paths import CONFIGS_DIR, resolve
from .utils import (AverageMeter, Tracker, count_parameters, describe_hardware, get_device,
                    load_config, resolve_num_workers, run_name, save_json, set_seed, warmup_cosine)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=str(CONFIGS_DIR / "planes_classifier.yaml"))
    p.add_argument("overrides", nargs="*", help="surcharges cle=valeur, ex. train.epochs=5")
    return p.parse_args()


def autocast(device: torch.device, enabled: bool):
    if enabled and device.type == "cuda":
        return torch.autocast(device_type="cuda", dtype=torch.float16)
    return contextlib.nullcontext()


def build_datasets(cfg: dict):
    d = cfg["data"]
    size = int(d["img_size"])
    train_tf, eval_tf = ClassificationTransform(size, train=True), ClassificationTransform(size, train=False)
    if d["source"] == "synthetic":
        n = int(d.get("synthetic_size", 600))
        return (SyntheticPlanesDataset(n, train_tf, seed=1), SyntheticPlanesDataset(n // 4, eval_tf, seed=2),
                SyntheticPlanesDataset(n // 4, eval_tf, seed=3), None)

    df = load_fetal_planes_db(resolve(d["root"]))
    train_df, val_df = patient_split(df[df["split"] == "train"], d.get("val_fraction", 0.15), cfg["seed"])
    test_df = df[df["split"] == "test"]
    external = None
    africa_root = d.get("africa_root")
    if africa_root and resolve(africa_root).exists():
        try:
            adf = load_africa(resolve(africa_root))
            if len(adf):
                external = PlanesDataset(adf, eval_tf)
        except (FileNotFoundError, KeyError) as exc:
            print(f"[Afrique] test externe ignoré : {exc}")
    return PlanesDataset(train_df, train_tf), PlanesDataset(val_df, eval_tf), PlanesDataset(test_df, eval_tf), external


def labels_of(ds) -> np.ndarray:
    return ds.labels if hasattr(ds, "labels") else ds.df["label"].to_numpy()


def train_one_epoch(model, loader, criterion, optimizer, scheduler, scaler, device, amp, grad_clip):
    model.train()
    meter = AverageMeter()
    for batch in loader:
        x = batch["image"].to(device, non_blocking=True)
        y = batch["label"].to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with autocast(device, amp):
            loss = criterion(model(x), y)
        scaler.scale(loss).backward()
        if grad_clip:
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
        meter.update(loss.item(), x.size(0))
    return meter.avg


@torch.no_grad()
def predict(model, loader, device, amp) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    ys, ps = [], []
    for batch in loader:
        x = batch["image"].to(device, non_blocking=True)
        with autocast(device, amp):
            logits = model(x)
        ps.append(logits.argmax(1).cpu().numpy())
        ys.append(batch["label"].numpy())
    return np.concatenate(ys), np.concatenate(ps)


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config, args.overrides)
    enforce_from_scratch()
    set_seed(cfg["seed"])
    device = get_device(cfg.get("device", "auto"))
    tcfg, mcfg = cfg["train"], cfg["model"]
    amp = bool(tcfg.get("amp", True)) and device.type == "cuda"

    train_ds, val_ds, test_ds, ext_ds = build_datasets(cfg)
    classes = PLANE_CLASSES
    bs = int(tcfg["batch_size"])
    workers = resolve_num_workers(cfg["data"].get("num_workers", "auto"))
    loader_kw = dict(num_workers=workers, pin_memory=device.type == "cuda", persistent_workers=workers > 0)

    y_train = labels_of(train_ds)
    sampler, weights = None, None
    balance = cfg["data"].get("balance", "class_weights")
    if balance == "sampler":
        counts = np.bincount(y_train, minlength=len(classes))
        sw = 1.0 / np.maximum(counts[y_train], 1)
        sampler = WeightedRandomSampler(torch.as_tensor(sw, dtype=torch.double), len(sw), replacement=True)
    elif balance == "class_weights":
        weights = torch.tensor(class_weights(y_train, len(classes)), device=device)

    train_loader = DataLoader(train_ds, batch_size=bs, shuffle=sampler is None, sampler=sampler,
                              drop_last=len(train_ds) > bs, **loader_kw)
    val_loader = DataLoader(val_ds, batch_size=bs, **loader_kw)
    test_loader = DataLoader(test_ds, batch_size=bs, **loader_kw)

    model = build_classifier(mcfg["name"], len(classes), 1, float(mcfg.get("dropout", 0.2))).to(device)
    criterion = nn.CrossEntropyLoss(weight=weights, label_smoothing=float(tcfg.get("label_smoothing", 0.0)))
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(tcfg["lr"]),
                                  weight_decay=float(tcfg["weight_decay"]))
    epochs = int(tcfg["epochs"])
    steps = len(train_loader)
    scheduler = warmup_cosine(optimizer, int(tcfg.get("warmup_epochs", 0)) * steps, epochs * steps)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    out_dir = resolve(cfg["output_dir"]) / run_name(mcfg["name"])
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.yaml").write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")
    tracker = Tracker(cfg, out_dir.name)

    print(f"Appareil : {describe_hardware(device)} | AMP : {amp} | workers : {workers}")
    print(f"Modèle : {mcfg['name']} (from scratch, {count_parameters(model) / 1e6:.2f} M paramètres)")
    print(f"Images : train={len(train_ds)} val={len(val_ds)} test={len(test_ds)}"
          + (f" externe={len(ext_ds)}" if ext_ds else ""))
    print(f"Sorties : {out_dir}")

    best, bad, history = -1.0, 0, []
    patience = int(tcfg.get("patience", 10))
    for epoch in range(1, epochs + 1):
        t0 = time.time()
        loss = train_one_epoch(model, train_loader, criterion, optimizer, scheduler, scaler, device, amp,
                               float(tcfg.get("grad_clip", 0) or 0))
        y, p = predict(model, val_loader, device, amp)
        s = classification_summary(y, p, classes)
        row = {"epoch": epoch, "train_loss": loss, "val_macro_f1": s["macro_f1"], "val_accuracy": s["accuracy"],
               "lr": optimizer.param_groups[0]["lr"], "seconds": time.time() - t0}
        history.append(row)
        tracker.log_metrics({k: v for k, v in row.items() if k != "epoch"}, step=epoch)
        print(f"[{epoch:03d}/{epochs}] perte={loss:.4f}  F1-macro val={s['macro_f1']:.4f}  "
              f"acc val={s['accuracy']:.4f}  ({row['seconds']:.0f} s)")
        if s["macro_f1"] > best:
            best, bad = s["macro_f1"], 0
            torch.save({
                "task": "planes", "model_name": mcfg["name"],
                "model_kwargs": {"num_classes": len(classes), "in_channels": 1,
                                 "dropout": float(mcfg.get("dropout", 0.2))},
                "state_dict": model.state_dict(), "classes": classes,
                "input_size": int(cfg["data"]["img_size"]), "normalization": "zscore_per_image",
                "preprocess": "letterbox_square", "epoch": epoch,
                "metrics": {"val_macro_f1": float(s["macro_f1"]), "val_accuracy": float(s["accuracy"])},
                "config": cfg, "trained_from_scratch": True,
            }, out_dir / "best.pt")
        else:
            bad += 1
            if bad >= patience:
                print(f"Arrêt anticipé : pas d'amélioration depuis {patience} époques.")
                break
    save_json(history, out_dir / "history.json")

    ckpt = torch.load(out_dir / "best.pt", map_location=device, weights_only=True)
    model.load_state_dict(ckpt["state_dict"])
    results = {"best_epoch": ckpt["epoch"]}
    evals = [("val", val_loader), ("test", test_loader)]
    if ext_ds is not None:
        evals.append(("externe_afrique", DataLoader(ext_ds, batch_size=bs, **loader_kw)))
    for name, loader in evals:
        y, p = predict(model, loader, device, amp)
        summary = classification_summary(y, p, classes)
        results[name] = summary
        save_confusion_matrix(summary["confusion_matrix"], classes, out_dir / f"confusion_{name}.png",
                              f"Matrice de confusion ({name})")
        tracker.log_metrics({f"{name}_macro_f1": summary["macro_f1"], f"{name}_accuracy": summary["accuracy"]})
        tracker.log_artifact(out_dir / f"confusion_{name}.png")
        print(f"{name:>16} : F1-macro={summary['macro_f1']:.4f}  acc={summary['accuracy']:.4f}  "
              f"acc équilibrée={summary['balanced_accuracy']:.4f}")
    save_json(results, out_dir / "results.json")
    tracker.end()
    print(f"\nTerminé. Pour exporter vers le backend :\n"
          f"  python -m fetovision_ai.export_onnx {out_dir / 'best.pt'}")


if __name__ == "__main__":
    main()
