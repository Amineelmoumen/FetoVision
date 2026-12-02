"""Augmentations (torchvision.transforms.v2) et prétraitement partagé avec l'inférence.

Le prétraitement déterministe (letterbox, redimensionnement, z-score) vient de
fetovision_core.imaging : c'est exactement celui du backend en production.
"""
from __future__ import annotations

import numpy as np
import torch
from torchvision import tv_tensors
from torchvision.transforms import v2

from fetovision_core.imaging import letterbox_square, resize_for_segmentation


def _zscore_tensor(t: torch.Tensor) -> torch.Tensor:
    t = t.float() / 255.0
    return (t - t.mean()) / (t.std() + 1e-6)


class ClassificationTransform:
    """Image uint8 HxW -> tenseur float 1xSxS standardisé (+ augmentations à l'entraînement)."""

    def __init__(self, size: int = 224, train: bool = True):
        self.size = size
        self.aug = v2.Compose([
            v2.RandomResizedCrop(size, scale=(0.75, 1.0), ratio=(0.9, 1.1), antialias=True),
            v2.RandomHorizontalFlip(),
            v2.RandomApply([v2.RandomAffine(degrees=15, translate=(0.05, 0.05))], p=0.5),
            v2.RandomApply([v2.ColorJitter(brightness=0.25, contrast=0.25)], p=0.7),
            v2.RandomApply([v2.GaussianBlur(kernel_size=5, sigma=(0.1, 1.5))], p=0.3),
        ]) if train else None

    def __call__(self, img: np.ndarray) -> torch.Tensor:
        t = tv_tensors.Image(torch.from_numpy(np.ascontiguousarray(letterbox_square(img, self.size)))[None])
        if self.aug is not None:
            t = self.aug(t)
        return _zscore_tensor(t.as_subclass(torch.Tensor))


class SegmentationTransform:
    """(image, masque) uint8 -> tenseurs, mêmes transformations géométriques pour les deux.

    Binaire (défaut) : masque 1xHxW float 0/1. Multi-classe (multiclass=True) : carte
    d'étiquettes HxW entière (0 = fond), sans binarisation, pour l'entropie croisée.
    """

    def __init__(self, height: int = 256, width: int = 384, train: bool = True, multiclass: bool = False):
        self.height, self.width = height, width
        self.multiclass = multiclass
        self.geometric = v2.Compose([
            v2.RandomHorizontalFlip(),
            v2.RandomVerticalFlip(),
            v2.RandomApply([v2.RandomAffine(degrees=25, translate=(0.05, 0.05),
                                            scale=(0.85, 1.15))], p=0.7),
        ]) if train else None
        self.photometric = v2.Compose([
            v2.RandomApply([v2.ColorJitter(brightness=0.25, contrast=0.25)], p=0.7),
            v2.RandomApply([v2.GaussianBlur(kernel_size=5, sigma=(0.1, 1.5))], p=0.3),
        ]) if train else None

    def __call__(self, img: np.ndarray, mask: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        import cv2

        img = resize_for_segmentation(img, self.height, self.width)
        mask = cv2.resize(mask.astype(np.uint8), (self.width, self.height),
                          interpolation=cv2.INTER_NEAREST)
        ti = tv_tensors.Image(torch.from_numpy(np.ascontiguousarray(img))[None])
        tm = tv_tensors.Mask(torch.from_numpy(np.ascontiguousarray(mask))[None])
        if self.geometric is not None:
            ti, tm = self.geometric(ti, tm)
        if self.photometric is not None:
            ti = self.photometric(ti)
        x = _zscore_tensor(ti.as_subclass(torch.Tensor))
        if self.multiclass:
            return x, tm.as_subclass(torch.Tensor)[0].long()
        y = (tm.as_subclass(torch.Tensor) > 0).float()
        return x, y
