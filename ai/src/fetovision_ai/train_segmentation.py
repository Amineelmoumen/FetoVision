"""Entraînement de la segmentation de la tête fœtale (HC18) + évaluation du PC en mm.

Exemples (environnement activé, depuis la racine du repo) :
    python -m fetovision_ai.train_segmentation
    python -m fetovision_ai.train_segmentation model.name=attention_unet train.epochs=150
    python -m fetovision_ai.train_segmentation data.source=synthetic train.epochs=2   # test rapide

La métrique clinique est l'erreur absolue moyenne sur le périmètre céphalique
(PC, en mm), calculée après ajustement d'ellipse à la résolution d'origine,
comme dans le challenge HC18.
"""
from __future__ import annotations

import argparse
import contextlib
import time

import cv2
import numpy as np
import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader

from fetovision_core.biometry import head_biometry, largest_component

from .data.hc18 import HC18Dataset, ensure_masks, grouped_split, load_records
from .data.synthetic import SyntheticHeadDataset
from .data.transforms import SegmentationTransform
from .guard import enforce_from_scratch
from .losses import DiceBCELoss
from .metrics import dice_per_sample, iou_per_sample
from .models import build_segmenter
from .paths import CONFIGS_DIR, resolve
from .utils import (AverageMeter, Tracker, count_parameters, describe_hardware, get_device,
                    load_config, resolve_num_workers, run_name, save_json, set_seed, warmup_cosine)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=str(CONFIGS_DIR / "hc18_segmentation.yaml"))
    p.add_argument("overrides", nargs="*", help="surcharges cle=valeur, ex. train.epochs=5")
    return p.parse_args()


def autocast(device: torch.device, enabled: bool):
    if enabled and device.type == "cuda":
        return torch.autocast(device_type="cuda", dtype=torch.float16)
    return contextlib.nullcontext()


def build_datasets(cfg: dict):
    d = cfg["data"]
    h, w = int(d["height"]), int(d["width"])
    train_tf, eval_tf = SegmentationTransform(h, w, train=True), SegmentationTransform(h, w, train=False)
    if d["source"] == "synthetic":
        n = int(d.get("synthetic_size", 120))
        m = max(8, n // 5)
        return (SyntheticHeadDataset(n, train_tf, seed=1), SyntheticHeadDataset(m, eval_tf, seed=2),
                SyntheticHeadDataset(m, eval_tf, seed=3))
    records = load_records(resolve(d["root"]))
    masks = ensure_masks(records)
    tr, va, te = grouped_split(records, float(d.get("val_fraction", 0.15)),
                               float(d.get("test_fraction", 0.15)), int(cfg["seed"]))
    return HC18Dataset(tr, train_tf, masks), HC18Dataset(va, eval_tf, masks), HC18Dataset(te, eval_tf, masks)


def train_one_epoch(model, loader, criterion, optimizer, scheduler, scaler, device, amp, grad_clip):
    model.train()
    meter = AverageMeter()
    for batch in loader:
        x = batch["image"].to(device, non_blocking=True)
        y = batch["mask"].to(device, non_blocking=True)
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
def evaluate(model, loader, device, amp, dataset, with_hc: bool) -> dict:
    model.eval()
    dices, ious, hc_abs, hc_rel, failures = [], [], [], [], 0
    for batch in loader:
        x = batch["image"].to(device, non_blocking=True)
        y = batch["mask"].to(device, non_blocking=True)
        with autocast(device, amp):
            logits = model(x)
        dices += dice_per_sample(logits, y).tolist()
        ious += iou_per_sample(logits, y).tolist()
        if not with_hc:
            continue
        probs = torch.sigmoid(logits.float()).cpu().numpy()[:, 0]
        for prob, idx in zip(probs, batch["index"].tolist()):
            rec = dataset.records[idx]
            _, gt_mask = dataset.load_raw(idx)
            h0, w0 = gt_mask.shape[:2]
            pred = largest_component(cv2.resize(prob, (w0, h0), interpolation=cv2.INTER_LINEAR) > 0.5)
            ref = rec.hc_mm or head_biometry(gt_mask, rec.pixel_size_mm)["hc"]
            bio = head_biometry(pred, rec.pixel_size_mm)
            if bio is None:
                failures += 1
                hc_abs.append(ref)
                hc_rel.append(1.0)
            else:
                hc_abs.append(abs(bio["hc"] - ref))
                hc_rel.append(abs(bio["hc"] - ref) / ref)
    out = {"dice": float(np.mean(dices)), "iou": float(np.mean(ious))}
    if with_hc and hc_abs:
        out.update(hc_mae_mm=float(np.mean(hc_abs)), hc_median_ae_mm=float(np.median(hc_abs)),
                   hc_mape_pct=100 * float(np.mean(hc_rel)), hc_fit_failures=failures)
    return out


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config, args.overrides)
    enforce_from_scratch()
    set_seed(cfg["seed"])
    device = get_device(cfg.get("device", "auto"))
    tcfg, mcfg, dcfg = cfg["train"], cfg["model"], cfg["data"]
    amp = bool(tcfg.get("amp", True)) and device.type == "cuda"

    train_ds, val_ds, test_ds = build_datasets(cfg)
    bs = int(tcfg["batch_size"])
    workers = resolve_num_workers(dcfg.get("num_workers", "auto"))
    loader_kw = dict(num_workers=workers, pin_memory=device.type == "cuda", persistent_workers=workers > 0)
    train_loader = DataLoader(train_ds, batch_size=bs, shuffle=True, drop_last=len(train_ds) > bs, **loader_kw)
    val_loader = DataLoader(val_ds, batch_size=bs, **loader_kw)
    test_loader = DataLoader(test_ds, batch_size=bs, **loader_kw)

    model_kwargs = {"in_channels": 1, "out_channels": 1, "base_channels": int(mcfg.get("base_channels", 32)),
                    "depth": int(mcfg.get("depth", 4)), "dropout": float(mcfg.get("dropout", 0.1))}
    model = build_segmenter(mcfg["name"], **model_kwargs).to(device)
    criterion = DiceBCELoss(bce_weight=float(tcfg.get("bce_weight", 0.5)))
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
    print(f"Images : train={len(train_ds)} val={len(val_ds)} test={len(test_ds)}")
    print(f"Sorties : {out_dir}")

    best, bad, history = -1.0, 0, []
    patience = int(tcfg.get("patience", 20))
    hc_every = int(tcfg.get("hc_eval_every", 5))
    for epoch in range(1, epochs + 1):
        t0 = time.time()
        loss = train_one_epoch(model, train_loader, criterion, optimizer, scheduler, scaler, device, amp,
                               float(tcfg.get("grad_clip", 0) or 0))
        with_hc = epoch % hc_every == 0 or epoch == epochs
        ev = evaluate(model, val_loader, device, amp, val_ds, with_hc)
        row = {"epoch": epoch, "train_loss": loss, **{f"val_{k}": v for k, v in ev.items()},
               "lr": optimizer.param_groups[0]["lr"], "seconds": time.time() - t0}
        history.append(row)
        tracker.log_metrics({k: v for k, v in row.items() if k != "epoch"}, step=epoch)
        hc_txt = f"  PC : EAM={ev['hc_mae_mm']:.2f} mm" if "hc_mae_mm" in ev else ""
        print(f"[{epoch:03d}/{epochs}] perte={loss:.4f}  Dice val={ev['dice']:.4f}{hc_txt}  "
              f"({row['seconds']:.0f} s)")
        if ev["dice"] > best:
            best, bad = ev["dice"], 0
            torch.save({
                "task": "hc18", "model_name": mcfg["name"], "model_kwargs": model_kwargs,
                "state_dict": model.state_dict(), "input_height": int(dcfg["height"]),
                "input_width": int(dcfg["width"]), "normalization": "zscore_per_image",
                "epoch": epoch, "metrics": {"val_dice": float(ev["dice"])}, "config": cfg,
                "trained_from_scratch": True,
            }, out_dir / "best.pt")
        else:
            bad += 1
            if bad >= patience:
                print(f"Arrêt anticipé : pas d'amélioration depuis {patience} époques.")
                break
    save_json(history, out_dir / "history.json")

    ckpt = torch.load(out_dir / "best.pt", map_location=device, weights_only=True)
    model.load_state_dict(ckpt["state_dict"])
    results = {"best_epoch": ckpt["epoch"],
               "val": evaluate(model, val_loader, device, amp, val_ds, True),
               "test": evaluate(model, test_loader, device, amp, test_ds, True)}
    save_json(results, out_dir / "results.json")
    for split in ("val", "test"):
        r = results[split]
        tracker.log_metrics({f"final_{split}_{k}": v for k, v in r.items()})
        print(f"{split:>5} : Dice={r['dice']:.4f}  IoU={r['iou']:.4f}  PC EAM={r['hc_mae_mm']:.2f} mm "
              f"(médiane {r['hc_median_ae_mm']:.2f} mm, {r['hc_mape_pct']:.2f} %)")
    tracker.end()
    print(f"\nTerminé. Pour exporter vers le backend :\n"
          f"  python -m fetovision_ai.export_onnx {out_dir / 'best.pt'}")


if __name__ == "__main__":
    main()
