"""Données synthétiques pour tester le pipeline sans télécharger les vrais jeux.

Usage : `data.source=synthetic` dans la ligne de commande d'entraînement. Utile
pour vérifier qu'une machine (GPU, drivers, dépendances) est prête en 2 minutes.
Ces images n'ont AUCUNE valeur clinique.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from torch.utils.data import Dataset

from fetovision_core.biometry import EllipseFit, draw_ellipse


def _speckle(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    noise = rng.rayleigh(scale=0.35, size=img.shape)
    out = img.astype(np.float32) * noise + rng.normal(10, 6, size=img.shape)
    out = cv2.GaussianBlur(out, (5, 5), 1.2)
    return np.clip(out, 0, 255).astype(np.uint8)


def synthetic_head(seed: int, shape: tuple[int, int] = (540, 800)):
    """Image type « tête fœtale » : anneau brillant (crâne) + masque plein + taille de pixel."""
    rng = np.random.default_rng(seed)
    h, w = shape
    img = np.full(shape, 40, dtype=np.float32)
    a = rng.uniform(0.18, 0.32) * w
    b = a * rng.uniform(0.72, 0.9)
    cx, cy = rng.uniform(0.4, 0.6) * w, rng.uniform(0.4, 0.6) * h
    angle = rng.uniform(0, 180)
    fit = EllipseFit(cx, cy, 2 * a, 2 * b, angle)
    outer = draw_ellipse(shape, fit)
    inner = draw_ellipse(shape, EllipseFit(cx, cy, 2 * a - 16, 2 * b - 16, angle))
    img[outer > 0] = 90
    img[(outer > 0) & (inner == 0)] = 230                     # os du crâne
    cv2.line(img, (int(cx - a * 0.6), int(cy)), (int(cx + a * 0.6), int(cy)), 160, 3)  # écho médian
    pixel_size = float(rng.uniform(0.1, 0.25))
    return _speckle(img, rng), outer, pixel_size, fit.perimeter_px * pixel_size


@dataclass
class SyntheticRecord:
    pixel_size_mm: float
    hc_mm: float
    subject_id: str
    image_path: None = None


class SyntheticHeadDataset(Dataset):
    """Même interface que HC18Dataset (records, load_raw, __getitem__)."""

    def __init__(self, n: int, transform, seed: int = 0, shape: tuple[int, int] = (540, 800)):
        self.seeds = [seed * 100_000 + i for i in range(n)]
        self.shape = shape
        self.transform = transform
        self.records = []
        for s in self.seeds:
            _, _, px, hc = synthetic_head(s, shape)
            self.records.append(SyntheticRecord(px, hc, f"synth{s}"))

    def __len__(self) -> int:
        return len(self.seeds)

    def load_raw(self, i: int):
        img, mask, _, _ = synthetic_head(self.seeds[i], self.shape)
        return img, mask

    def __getitem__(self, i: int) -> dict:
        img, mask = self.load_raw(i)
        x, y = self.transform(img, mask)
        return {"image": x, "mask": y, "index": i}


def synthetic_plane(label: int, seed: int, size: int = 256) -> np.ndarray:
    """Motif simple et distinct par classe (6 classes) pour tester la classification."""
    rng = np.random.default_rng(seed)
    img = np.full((size, size), 35, dtype=np.float32)
    c = (int(size / 2 + rng.integers(-20, 20)), int(size / 2 + rng.integers(-20, 20)))
    r = int(size * rng.uniform(0.25, 0.35))
    if label == 0:    # abdomen : grand anneau
        cv2.ellipse(img, c, (r, int(r * 0.9)), 0, 0, 360, 200, 6)
    elif label == 1:  # cerveau : anneau + ligne médiane
        cv2.ellipse(img, c, (r, int(r * 0.8)), 0, 0, 360, 220, 8)
        cv2.line(img, (c[0] - r, c[1]), (c[0] + r, c[1]), 170, 3)
    elif label == 2:  # fémur : barre brillante
        ang = rng.uniform(-0.5, 0.5)
        d = (int(np.cos(ang) * r), int(np.sin(ang) * r))
        cv2.line(img, (c[0] - d[0], c[1] - d[1]), (c[0] + d[0], c[1] + d[1]), 240, 10)
    elif label == 3:  # thorax : anneau + petit cercle
        cv2.ellipse(img, c, (r, r), 0, 0, 360, 190, 5)
        cv2.circle(img, (c[0] + r // 3, c[1]), r // 3, 150, -1)
    elif label == 4:  # col : bande horizontale
        cv2.rectangle(img, (c[0] - r, c[1] - 10), (c[0] + r, c[1] + 10), 180, -1)
    else:             # autre : taches aléatoires
        for _ in range(6):
            p = (int(rng.integers(20, size - 20)), int(rng.integers(20, size - 20)))
            cv2.circle(img, p, int(rng.integers(5, 20)), int(rng.integers(100, 230)), -1)
    return _speckle(img, rng)


def make_synthetic_yolo_dataset(root, n_train: int = 24, n_val: int = 8, size: int = 256, seed: int = 0):
    """Petit jeu au format YOLO (2 classes fictives) pour tester la détection sans données.

    Renvoie le chemin du data.yaml.
    """
    from pathlib import Path

    root = Path(root)
    names = {0: "structure_allongee", 1: "structure_ronde"}
    rng = np.random.default_rng(seed)
    for split, n in (("train", n_train), ("val", n_val)):
        (root / "images" / split).mkdir(parents=True, exist_ok=True)
        (root / "labels" / split).mkdir(parents=True, exist_ok=True)
        for i in range(n):
            img = np.full((size, size), 35, dtype=np.float32)
            lines = []
            for _ in range(int(rng.integers(1, 4))):
                cls = int(rng.integers(0, 2))
                w, h = (rng.uniform(0.25, 0.4), rng.uniform(0.06, 0.1)) if cls == 0 else \
                    (rng.uniform(0.1, 0.18),) * 2
                cx, cy = rng.uniform(w / 2 + 0.02, 1 - w / 2 - 0.02), rng.uniform(h / 2 + 0.02, 1 - h / 2 - 0.02)
                center = (int(cx * size), int(cy * size))
                axes = (max(1, int(w * size / 2)), max(1, int(h * size / 2)))
                cv2.ellipse(img, center, axes, 0, 0, 360, 210 if cls == 0 else 150, -1)
                lines.append(f"{cls} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
            cv2.imwrite(str(root / "images" / split / f"{split}_{i:04d}.png"), _speckle(img, rng))
            (root / "labels" / split / f"{split}_{i:04d}.txt").write_text("\n".join(lines) + "\n")
    yaml_path = root / "data.yaml"
    yaml_path.write_text(
        f"path: {root.resolve().as_posix()}\ntrain: images/train\nval: images/val\nnames:\n"
        + "".join(f"  {k}: {v}\n" for k, v in names.items()), encoding="utf-8")
    return yaml_path


class SyntheticPlanesDataset(Dataset):
    def __init__(self, n: int, transform, num_classes: int = 6, seed: int = 0):
        self.items = [(i % num_classes, seed * 100_000 + i) for i in range(n)]
        self.transform = transform

    def __len__(self) -> int:
        return len(self.items)

    @property
    def labels(self) -> np.ndarray:
        return np.array([lab for lab, _ in self.items])

    def __getitem__(self, i: int) -> dict:
        label, seed = self.items[i]
        return {"image": self.transform(synthetic_plane(label, seed)), "label": label}
