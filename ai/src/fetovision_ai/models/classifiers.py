"""Classifieurs de plans échographiques, tous initialisés aléatoirement (from scratch).

- fetonet : petit CNN maison (≈ 3 M paramètres), base de référence rapide.
- resnet18/34/50, efficientnet_b0, densenet121, convnext_tiny/small : architectures
  torchvision créées avec weights=None, première couche adaptée aux niveaux de gris.
  (ConvNeXt est gourmand en données : à comparer, pas forcément à privilégier.)
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torchvision


def _conv_bn(in_ch: int, out_ch: int) -> list[nn.Module]:
    return [nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False), nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True)]


class FetoNet(nn.Module):
    """5 blocs (conv-bn-relu x2 + max-pool) puis moyenne globale et couche dense."""

    def __init__(self, num_classes: int, in_channels: int = 1, widths=(32, 64, 128, 256, 384),
                 dropout: float = 0.3):
        super().__init__()
        layers: list[nn.Module] = []
        prev = in_channels
        for w in widths:
            layers += _conv_bn(prev, w) + _conv_bn(w, w) + [nn.MaxPool2d(2)]
            prev = w
        self.features = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(nn.Flatten(), nn.Dropout(dropout), nn.Linear(prev, num_classes))
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.pool(self.features(x)))


def _replace_first_conv(conv: nn.Conv2d, in_channels: int) -> nn.Conv2d:
    new = nn.Conv2d(in_channels, conv.out_channels, conv.kernel_size, conv.stride, conv.padding,
                    bias=conv.bias is not None)
    nn.init.kaiming_normal_(new.weight, mode="fan_out", nonlinearity="relu")
    return new


def build_classifier(name: str, num_classes: int, in_channels: int = 1,
                     dropout: float = 0.2) -> nn.Module:
    """Fabrique de classifieurs. Ne charge JAMAIS de poids pré-entraînés."""
    from ..guard import enforce_from_scratch

    enforce_from_scratch()
    name = name.lower()
    tv = torchvision.models
    if name == "fetonet":
        return FetoNet(num_classes, in_channels, dropout=max(dropout, 0.3))
    if name in {"resnet18", "resnet34", "resnet50"}:
        model = getattr(tv, name)(weights=None, num_classes=num_classes)
        model.conv1 = _replace_first_conv(model.conv1, in_channels)
        if dropout > 0:
            model.fc = nn.Sequential(nn.Dropout(dropout), model.fc)
        return model
    if name == "efficientnet_b0":
        model = tv.efficientnet_b0(weights=None, num_classes=num_classes, dropout=dropout)
        model.features[0][0] = _replace_first_conv(model.features[0][0], in_channels)
        return model
    if name == "densenet121":
        model = tv.densenet121(weights=None, num_classes=num_classes, drop_rate=dropout)
        model.features.conv0 = _replace_first_conv(model.features.conv0, in_channels)
        return model
    if name in {"convnext_tiny", "convnext_small"}:
        model = getattr(tv, name)(weights=None, num_classes=num_classes)
        model.features[0][0] = _replace_first_conv(model.features[0][0], in_channels)
        return model
    raise ValueError(f"Modèle inconnu : {name}")
