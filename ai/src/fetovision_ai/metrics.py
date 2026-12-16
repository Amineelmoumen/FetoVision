"""Métriques d'évaluation (segmentation et classification)."""
from __future__ import annotations

import numpy as np
import torch


@torch.no_grad()
def dice_per_sample(logits: torch.Tensor, target: torch.Tensor, threshold: float = 0.5) -> torch.Tensor:
    pred = (torch.sigmoid(logits.float()) > threshold).float()
    dims = tuple(range(1, pred.ndim))
    inter = (pred * target).sum(dims)
    union = pred.sum(dims) + target.sum(dims)
    return torch.where(union > 0, 2 * inter / union.clamp(min=1e-6), torch.ones_like(union))


@torch.no_grad()
def iou_per_sample(logits: torch.Tensor, target: torch.Tensor, threshold: float = 0.5) -> torch.Tensor:
    pred = (torch.sigmoid(logits.float()) > threshold).float()
    dims = tuple(range(1, pred.ndim))
    inter = (pred * target).sum(dims)
    union = (pred + target).clamp(max=1).sum(dims)
    return torch.where(union > 0, inter / union.clamp(min=1e-6), torch.ones_like(union))


@torch.no_grad()
def multiclass_dice(labels_pred: torch.Tensor, labels_true: torch.Tensor, num_classes: int) -> np.ndarray:
    """Dice par image et par classe de premier plan (tableau N x (C-1)).

    NaN quand la classe est absente de la prédiction ET de la référence : une image sans CSP
    bien prédite sans CSP ne gonfle pas le score (moyenne avec np.nanmean).
    """
    out = np.full((labels_true.shape[0], num_classes - 1), np.nan)
    for c in range(1, num_classes):
        pred, true = (labels_pred == c).float(), (labels_true == c).float()
        dims = tuple(range(1, pred.ndim))
        inter, total = (pred * true).sum(dims), pred.sum(dims) + true.sum(dims)
        dice = (2 * inter / total.clamp(min=1e-6)).cpu().numpy()
        out[:, c - 1] = np.where(total.cpu().numpy() > 0, dice, np.nan)
    return out


def classification_summary(y_true: np.ndarray, y_pred: np.ndarray, class_names: list[str]) -> dict:
    from sklearn.metrics import (accuracy_score, balanced_accuracy_score, classification_report,
                                 confusion_matrix, f1_score)

    labels = list(range(len(class_names)))
    # macro-F1 calculé sur les classes présentes dans la vérité terrain (le jeu africain
    # n'a que 4 plans : les classes absentes ne doivent pas compter pour 0)
    present = sorted(set(np.asarray(y_true).tolist()))
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", labels=present, zero_division=0)),
        "report": classification_report(y_true, y_pred, labels=labels, target_names=class_names,
                                        zero_division=0, output_dict=True),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }


def save_confusion_matrix(cm: list[list[int]], class_names: list[str], path, title: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cm_arr = np.array(cm)
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.imshow(cm_arr, cmap="Blues")
    ax.set_xticks(range(len(class_names)), class_names, rotation=40, ha="right")
    ax.set_yticks(range(len(class_names)), class_names)
    for i in range(cm_arr.shape[0]):
        for j in range(cm_arr.shape[1]):
            ax.text(j, i, int(cm_arr[i, j]), ha="center", va="center",
                    color="white" if cm_arr[i, j] > cm_arr.max() / 2 else "black", fontsize=9)
    ax.set_xlabel("Prédit")
    ax.set_ylabel("Réel")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
