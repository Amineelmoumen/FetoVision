"""Fonctions de perte."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class DiceBCELoss(nn.Module):
    """BCE + Dice (soft) : la BCE stabilise le début d'entraînement, le Dice
    optimise directement le recouvrement (classe « tête » minoritaire)."""

    def __init__(self, bce_weight: float = 0.5, smooth: float = 1.0):
        super().__init__()
        self.bce_weight = bce_weight
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        logits = logits.float()
        bce = F.binary_cross_entropy_with_logits(logits, target)
        probs = torch.sigmoid(logits)
        dims = tuple(range(1, probs.ndim))
        inter = (probs * target).sum(dims)
        union = probs.sum(dims) + target.sum(dims)
        dice = 1 - ((2 * inter + self.smooth) / (union + self.smooth)).mean()
        return self.bce_weight * bce + (1 - self.bce_weight) * dice


class DiceCELoss(nn.Module):
    """Entropie croisée + Dice des classes de premier plan, pour la segmentation multi-classe
    (structures cérébrales, abdomen optimal / sous-optimal).

    Le Dice est calculé sur tout le lot et par classe : une petite structure présente dans peu
    d'images (CSP, ventricules) pèse autant que le cerveau. logits : NxCxHxW, cible : NxHxW.
    """

    def __init__(self, num_classes: int, ce_weight: float = 0.5, smooth: float = 1.0,
                 class_weights: list[float] | None = None):
        super().__init__()
        self.num_classes = num_classes
        self.ce_weight = ce_weight
        self.smooth = smooth
        weights = torch.tensor(class_weights, dtype=torch.float32) if class_weights else None
        self.register_buffer("class_weights", weights, persistent=False)

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        logits = logits.float()
        ce = F.cross_entropy(logits, target, weight=self.class_weights)
        probs = torch.softmax(logits, dim=1)
        onehot = F.one_hot(target, self.num_classes).permute(0, 3, 1, 2).float()
        dims = (0, 2, 3)
        inter = (probs * onehot).sum(dims)
        union = probs.sum(dims) + onehot.sum(dims)
        dice = (2 * inter + self.smooth) / (union + self.smooth)
        return self.ce_weight * ce + (1 - self.ce_weight) * (1 - dice[1:].mean())
