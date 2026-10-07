"""Fabriques de modèles (toujours initialisés aléatoirement)."""
from __future__ import annotations

import torch.nn as nn

from .classifiers import FetoNet, build_classifier
from .unet import UNet

__all__ = ["FetoNet", "UNet", "build_classifier", "build_segmenter"]


def build_segmenter(name: str = "unet", in_channels: int = 1, out_channels: int = 1,
                    base_channels: int = 32, depth: int = 4, dropout: float = 0.1) -> nn.Module:
    """U-Net maison par défaut ; variantes MONAI : monai_unet, attention_unet, unetplusplus
    (initialisation aléatoire elles aussi)."""
    from ..guard import enforce_from_scratch

    enforce_from_scratch()
    name = name.lower()
    if name == "unet":
        return UNet(in_channels, out_channels, base_channels, depth, dropout)
    channels = tuple(base_channels * 2 ** i for i in range(depth + 1))
    strides = (2,) * depth
    if name == "monai_unet":
        from monai.networks.nets import UNet as MonaiUNet

        return MonaiUNet(spatial_dims=2, in_channels=in_channels, out_channels=out_channels,
                         channels=channels, strides=strides, num_res_units=2, dropout=dropout)
    if name == "attention_unet":
        from monai.networks.nets import AttentionUnet

        return AttentionUnet(spatial_dims=2, in_channels=in_channels, out_channels=out_channels,
                             channels=channels, strides=strides, dropout=dropout)
    if name == "unetplusplus":
        from monai.networks.nets import BasicUNetPlusPlus

        b = base_channels
        net = BasicUNetPlusPlus(spatial_dims=2, in_channels=in_channels, out_channels=out_channels,
                                features=(b, b, 2 * b, 4 * b, 8 * b, b), dropout=dropout)
        return FirstOutput(net)
    raise ValueError(f"Segmenteur inconnu : {name}")


class FirstOutput(nn.Module):
    """U-Net++ (MONAI) renvoie une liste de sorties : on garde la sortie finale."""

    def __init__(self, net: nn.Module):
        super().__init__()
        self.net = net

    def forward(self, x):
        out = self.net(x)
        return out[0] if isinstance(out, (list, tuple)) else out
