"""Entraînement des segmentations : tête (M2), structures cérébrales (M2/M5), abdomen (M3).

Exemples (environnement activé, depuis la racine du repo) :
    python -m fetovision_ai.train_segmentation                                    # tête, HC18
    python -m fetovision_ai.train_segmentation --config ai/configs/hc18_structures.yaml
    python -m fetovision_ai.train_segmentation --config ai/configs/acouslic_segmentation.yaml
    python -m fetovision_ai.train_segmentation model.name=attention_unet train.epochs=150
    python -m fetovision_ai.train_segmentation data.source=synthetic train.epochs=2   # test rapide

Tâches (clé « task » de la configuration) :

- hc18 : masque binaire de la tête ; métrique clinique = erreur sur le PC en mm après
  ajustement d'ellipse à la résolution d'origine, comme dans le challenge HC18 ;
- hc18_structures : 0 fond, 1 cerveau, 2 CSP, 3 ventricules ; Dice par structure ;
- acouslic : 0 fond, 1 abdomen en coupe optimale, 2 sous-optimale ; Dice de l'abdomen,
  reconnaissance de la coupe, erreur sur le PA en mm par image et par cas (image choisie par le
  modèle dans tout le cas).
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

from fetovision_core.biometry import abdominal_biometry, head_biometry, largest_component

from .data.acouslic import ABDOMEN_CLASSES, AcouslicDataset, case_reference_ac, load_frames, split_frames
from .data.hc18 import (STRUCTURE_CLASSES, HC18Dataset, attach_structures, ensure_masks, load_records,
                        split_records)
from .data.synthetic import SyntheticAbdomenDataset, SyntheticHeadDataset, SyntheticStructuresDataset
from .data.transforms import SegmentationTransform
from .guard import enforce_from_scratch
from .losses import DiceBCELoss, DiceCELoss
from .metrics import dice_per_sample, iou_per_sample, multiclass_dice
from .models import build_segmenter
from .paths import CONFIGS_DIR, resolve
from .utils import (AverageMeter, Tracker, count_parameters, describe_hardware, get_device,
                    load_config, resolve_num_workers, run_name, save_json, set_seed, warmup_cosine)

TASK_CLASSES = {"hc18": ("fond", "tete"), "hc18_structures": STRUCTURE_CLASSES, "acouslic": ABDOMEN_CLASSES}
MIN_AREA_PX = 200  # en dessous, la prédiction est considérée vide (pas d'abdomen)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=str(CONFIGS_DIR / "hc18_segmentation.yaml"))
    p.add_argument("overrides", nargs="*", help="surcharges cle=valeur, ex. train.epochs=5")
    return p.parse_args()


def task_of(cfg: dict) -> str:
    task = cfg.get("task", "hc18")
    if task not in TASK_CLASSES:
        raise ValueError(f"Tâche inconnue : {task} (choix : {sorted(TASK_CLASSES)})")
    return task


def is_multiclass(task: str) -> bool:
    """La tête reste binaire (1 sortie, sigmoïde) : modèles et exports existants inchangés."""
    return task != "hc18"


def autocast(device: torch.device, enabled: bool):
    if enabled and device.type == "cuda":
        return torch.autocast(device_type="cuda", dtype=torch.float16)
    return contextlib.nullcontext()


def build_datasets(cfg: dict):
    task, d = task_of(cfg), cfg["data"]
    h, w = int(d["height"]), int(d["width"])
    multi = is_multiclass(task)
    train_tf = SegmentationTransform(h, w, train=True, multiclass=multi)
    eval_tf = SegmentationTransform(h, w, train=False, multiclass=multi)
    split_file = resolve(d["split_file"]) if d.get("split_file") else None
    if d["source"] == "synthetic":
        n = int(d.get("synthetic_size", 120))
        m = max(8, n // 5)
        cls = {"hc18": SyntheticHeadDataset, "hc18_structures": SyntheticStructuresDataset,
               "acouslic": SyntheticAbdomenDataset}[task]
        return cls(n, train_tf, seed=1), cls(m, eval_tf, seed=2), cls(m, eval_tf, seed=3)
    if task == "acouslic":
        frames = load_frames(resolve(d["root"]), include_negatives=bool(d.get("include_negatives", True)))
        tr, va, te = split_frames(frames, split_file)
        return AcouslicDataset(tr, train_tf), AcouslicDataset(va, eval_tf), AcouslicDataset(te, eval_tf)
    records = load_records(resolve(d["root"]))
    tr, va, te = split_records(records, split_file, float(d.get("val_fraction", 0.15)),
                               float(d.get("test_fraction", 0.15)), int(cfg["seed"]))
    if task == "hc18_structures":
        attach_structures(records, resolve(d["structures_root"]))
        return tuple(HC18Dataset(part, tf, target="structures") for part, tf in
                     ((tr, train_tf), (va, eval_tf), (te, eval_tf)))
    masks = ensure_masks(records)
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


def _probabilities_at_original_size(probs: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """CxHxW (taille du réseau) -> HxWxC à la taille d'origine de l'image."""
    h0, w0 = shape
    resized = cv2.resize(np.ascontiguousarray(probs.transpose(1, 2, 0)), (w0, h0), interpolation=cv2.INTER_LINEAR)
    return resized[..., None] if resized.ndim == 2 else resized


@torch.no_grad()
def evaluate(model, loader, device, amp, dataset, with_clinical: bool, task: str = "hc18") -> dict:
    model.eval()
    if task == "hc18":
        return _evaluate_head(model, loader, device, amp, dataset, with_clinical)
    num_classes = len(TASK_CLASSES[task])
    per_class, abdomen_dice = [], []
    ac_abs, ac_rel, frame_true, frame_pred, best_of_case = [], [], [], [], {}
    for batch in loader:
        x = batch["image"].to(device, non_blocking=True)
        y = batch["mask"].to(device, non_blocking=True)
        with autocast(device, amp):
            logits = model(x).float()
        labels = logits.argmax(1)
        per_class.append(multiclass_dice(labels, y, num_classes))
        if task != "acouslic":
            continue
        fg_pred, fg_true = (labels > 0).float(), (y > 0).float()
        inter, total = (fg_pred * fg_true).sum((1, 2)), fg_pred.sum((1, 2)) + fg_true.sum((1, 2))
        abdomen_dice += torch.where(total > 0, 2 * inter / total.clamp(min=1e-6), torch.ones_like(total)).tolist()
        if not with_clinical:
            continue
        probs = torch.softmax(logits, 1).cpu().numpy()
        for prob, idx in zip(probs, batch["index"].tolist()):
            rec = dataset.records[idx]
            _, gt = dataset.load_raw(idx)
            pred = _probabilities_at_original_size(prob, gt.shape).argmax(-1)
            abdomen = largest_component(pred > 0)
            area = int(abdomen.sum())
            cls_pred = 0 if area < MIN_AREA_PX else 1 + int(np.argmax(np.bincount(pred[abdomen > 0], minlength=3)[1:]))
            frame_true.append(rec.frame_class)
            frame_pred.append(cls_pred)
            bio = abdominal_biometry(abdomen, rec.pixel_size_mm) if area >= MIN_AREA_PX else None
            if rec.frame_class in (1, 2):
                ref = rec.ac_mask_mm or (abdominal_biometry(gt > 0, rec.pixel_size_mm) or {}).get("ac")
                if ref:
                    err = abs(bio["ac"] - ref) if bio else ref
                    ac_abs.append(err)
                    ac_rel.append(err / ref)
            score = int((pred == 1).sum())  # l'image retenue pour un cas : la plus « optimale »
            if bio and score > best_of_case.get(rec.case_id, (-1, None))[0]:
                best_of_case[rec.case_id] = (score, bio["ac"])
    dice = np.concatenate(per_class) if per_class else np.zeros((0, num_classes - 1))
    with np.errstate(all="ignore"):
        class_dice = np.nanmean(dice, axis=0) if len(dice) else np.full(num_classes - 1, np.nan)
    out = {f"dice_{name}": float(v) for name, v in zip(TASK_CLASSES[task][1:], class_dice) if np.isfinite(v)}
    if task == "acouslic":
        out["dice"] = float(np.mean(abdomen_dice)) if abdomen_dice else 0.0
    else:
        finite = class_dice[np.isfinite(class_dice)]
        out["dice"] = float(finite.mean()) if len(finite) else 0.0
    if task == "acouslic" and with_clinical:
        if ac_abs:
            out.update(ac_mae_mm=float(np.mean(ac_abs)), ac_median_ae_mm=float(np.median(ac_abs)),
                       ac_mape_pct=100 * float(np.mean(ac_rel)))
        if frame_true:
            t, p = np.array(frame_true), np.array(frame_pred)
            out["frame_accuracy"] = float((t == p).mean())
            out["frame_confusion"] = [[int(((t == i) & (p == j)).sum()) for j in range(3)] for i in range(3)]
        references = case_reference_ac(dataset.records) if hasattr(dataset, "records") else {}
        errors = [abs(best_of_case[c][1] - ref) for c, ref in references.items() if c in best_of_case]
        missed = sum(1 for c in references if c not in best_of_case)
        if errors or missed:
            out.update(case_ac_mae_mm=float(np.mean(errors)) if errors else float("nan"), case_missed=missed,
                       case_count=len(references))
    return out


def _evaluate_head(model, loader, device, amp, dataset, with_hc: bool) -> dict:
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


def summary_line(task: str, ev: dict) -> str:
    """Résumé lisible d'une évaluation (une ligne)."""
    parts = [f"Dice={ev['dice']:.4f}"]
    if "iou" in ev:
        parts.append(f"IoU={ev['iou']:.4f}")
    if task == "hc18" and "hc_mae_mm" in ev:
        parts.append(f"PC EAM={ev['hc_mae_mm']:.2f} mm (médiane {ev['hc_median_ae_mm']:.2f} mm, "
                     f"{ev['hc_mape_pct']:.2f} %)")
    if task == "hc18_structures":
        parts += [f"{k.removeprefix('dice_')}={v:.3f}" for k, v in ev.items() if k.startswith("dice_")]
    if task == "acouslic":
        if "ac_mae_mm" in ev:
            parts.append(f"PA EAM={ev['ac_mae_mm']:.2f} mm (médiane {ev['ac_median_ae_mm']:.2f} mm)")
        if "frame_accuracy" in ev:
            parts.append(f"coupe reconnue={100 * ev['frame_accuracy']:.1f} %")
        if ev.get("case_count"):
            parts.append(f"PA par cas={ev['case_ac_mae_mm']:.2f} mm ({ev['case_missed']} cas sans abdomen)")
    return "  ".join(parts)


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config, args.overrides)
    enforce_from_scratch()
    set_seed(cfg["seed"])
    device = get_device(cfg.get("device", "auto"))
    task = task_of(cfg)
    classes = list(TASK_CLASSES[task])
    tcfg, mcfg, dcfg = cfg["train"], cfg["model"], cfg["data"]
    amp = bool(tcfg.get("amp", True)) and device.type == "cuda"

    train_ds, val_ds, test_ds = build_datasets(cfg)
    bs = int(tcfg["batch_size"])
    workers = resolve_num_workers(dcfg.get("num_workers", "auto"))
    loader_kw = dict(num_workers=workers, pin_memory=device.type == "cuda", persistent_workers=workers > 0)
    train_loader = DataLoader(train_ds, batch_size=bs, shuffle=True, drop_last=len(train_ds) > bs, **loader_kw)
    val_loader = DataLoader(val_ds, batch_size=bs, **loader_kw)
    test_loader = DataLoader(test_ds, batch_size=bs, **loader_kw)

    multi = is_multiclass(task)
    model_kwargs = {"in_channels": 1, "out_channels": len(classes) if multi else 1,
                    "base_channels": int(mcfg.get("base_channels", 32)), "depth": int(mcfg.get("depth", 4)),
                    "dropout": float(mcfg.get("dropout", 0.1))}
    model = build_segmenter(mcfg["name"], **model_kwargs).to(device)
    if multi:
        criterion = DiceCELoss(len(classes), ce_weight=float(tcfg.get("ce_weight", 0.5)),
                               class_weights=tcfg.get("class_weights")).to(device)
    else:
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

    print(f"Tâche : {task} ({', '.join(classes)})")
    print(f"Appareil : {describe_hardware(device)} | AMP : {amp} | workers : {workers}")
    print(f"Modèle : {mcfg['name']} (from scratch, {count_parameters(model) / 1e6:.2f} M paramètres)")
    print(f"Images : train={len(train_ds)} val={len(val_ds)} test={len(test_ds)}")
    print(f"Sorties : {out_dir}")

    best, bad, history = -1.0, 0, []
    patience = int(tcfg.get("patience", 20))
    clinical_every = int(tcfg.get("clinical_eval_every", tcfg.get("hc_eval_every", 5)))
    for epoch in range(1, epochs + 1):
        t0 = time.time()
        loss = train_one_epoch(model, train_loader, criterion, optimizer, scheduler, scaler, device, amp,
                               float(tcfg.get("grad_clip", 0) or 0))
        with_clinical = epoch % clinical_every == 0 or epoch == epochs
        ev = evaluate(model, val_loader, device, amp, val_ds, with_clinical, task)
        row = {"epoch": epoch, "train_loss": loss,
               **{f"val_{k}": v for k, v in ev.items() if isinstance(v, (int, float))},
               "lr": optimizer.param_groups[0]["lr"], "seconds": time.time() - t0}
        history.append(row)
        tracker.log_metrics({k: v for k, v in row.items() if k != "epoch"}, step=epoch)
        print(f"[{epoch:03d}/{epochs}] perte={loss:.4f}  val : {summary_line(task, ev)}  ({row['seconds']:.0f} s)")
        if ev["dice"] > best:
            best, bad = ev["dice"], 0
            torch.save({
                "task": task, "classes": classes, "model_name": mcfg["name"], "model_kwargs": model_kwargs,
                "state_dict": model.state_dict(), "input_height": int(dcfg["height"]),
                "input_width": int(dcfg["width"]), "normalization": "zscore_per_image",
                "activation": "softmax" if multi else "sigmoid",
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
    results = {"task": task, "best_epoch": ckpt["epoch"],
               "val": evaluate(model, val_loader, device, amp, val_ds, True, task),
               "test": evaluate(model, test_loader, device, amp, test_ds, True, task)}
    save_json(results, out_dir / "results.json")
    for split in ("val", "test"):
        r = results[split]
        tracker.log_metrics({f"final_{split}_{k}": v for k, v in r.items() if isinstance(v, (int, float))})
        print(f"{split:>5} : {summary_line(task, r)}")
    tracker.end()
    print(f"\nTerminé. Pour exporter vers le backend :\n"
          f"  python -m fetovision_ai.export_onnx {out_dir / 'best.pt'}")


if __name__ == "__main__":
    main()
