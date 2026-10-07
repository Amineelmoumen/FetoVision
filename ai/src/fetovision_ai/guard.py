"""Garde-fou « from scratch » : interdit tout téléchargement de poids pré-entraînés.

Règle du projet FetoVision : tous les modèles sont initialisés aléatoirement et
entraînés uniquement sur nos données. Les architectures connues (U-Net, ResNet,
EfficientNet, ConvNeXt, YOLO...) sont autorisées, leurs poids pré-entraînés ne le
sont pas.

`enforce_from_scratch()` enveloppe les fonctions de téléchargement de PyTorch,
torchvision, Hugging Face et Ultralytics : tout téléchargement de poids (.pt, .pth,
.safetensors, .onnx...) déclenche `PretrainedWeightsForbidden` ; les autres
fichiers (polices, archives de données) et nos propres checkpoints déjà présents
sur le disque restent utilisables. À appeler APRÈS
les imports des bibliothèques (les scripts d'entraînement et les fabriques de
modèles le font) ; plusieurs appels ne posent aucun problème.

`PretrainedWeightsForbidden` hérite de ConnectionError : les bibliothèques qui
tolèrent l'absence de réseau (ex. le test AMP d'Ultralytics) continuent alors
sans poids, ce qui est exactement le comportement voulu.
"""
from __future__ import annotations

import sys
from pathlib import Path

WEIGHT_SUFFIXES = (".pt", ".pth", ".tar", ".ckpt", ".bin", ".safetensors", ".onnx", ".engine",
                   ".tflite", ".h5", ".pkl", ".npz", ".msgpack", ".mlmodel", ".torchscript")
# fonctions qui ne servent qu'à charger des poids : toujours bloquées
ALWAYS_BLOCKED = ("load_state_dict_from_url", "snapshot_download")
# fonctions de téléchargement générique : bloquées seulement pour des fichiers de poids
SELECTIVE = ("download_url_to_file", "hf_hub_download", "attempt_download_asset", "safe_download")


class PretrainedWeightsForbidden(ConnectionError):
    """Levée quand du code tente de récupérer des poids pré-entraînés."""


def looks_like_weights(target) -> bool:
    name = str(target).split("?")[0].lower().rstrip("/")
    return name.endswith(WEIGHT_SUFFIXES)


def _would_download_weights(target) -> bool:
    """Vrai pour une URL de poids, ou un fichier de poids absent du disque (donc à télécharger).

    Nos propres checkpoints (best.pt déjà sur le disque) restent bien sûr chargeables.
    """
    if target is None or not looks_like_weights(target):
        return False
    text = str(target)
    if "://" in text:
        return True
    try:
        return not Path(text).exists()
    except OSError:
        return True


def _error(name: str, target) -> PretrainedWeightsForbidden:
    return PretrainedWeightsForbidden(
        f"FetoVision : poids pré-entraînés interdits ({name} -> {target}). Construisez le modèle "
        "sans poids (weights=None, pretrained=False, YOLO('yolo26n.yaml')...) : on entraîne from scratch.")


def _wrap(name: str, original):
    def guarded(*args, **kwargs):
        if name in ALWAYS_BLOCKED:
            raise _error(name, args[0] if args else kwargs)
        candidates = list(args[:2]) + [kwargs.get(k) for k in ("url", "file", "filename")]
        hit = next((c for c in candidates if _would_download_weights(c)), None)
        if hit is not None:
            raise _error(name, hit)
        return original(*args, **kwargs)

    guarded._fetovision_guard = True  # type: ignore[attr-defined]
    guarded.__name__ = getattr(original, "__name__", name)
    guarded.__doc__ = getattr(original, "__doc__", None)
    return guarded


def enforce_from_scratch() -> int:
    """Protège tous les modules déjà importés ; renvoie le nombre de fonctions enveloppées."""
    import torch.hub  # noqa: F401  (torch.hub est protégé en premier)

    patched = 0
    for module in list(sys.modules.values()):
        namespace = getattr(module, "__dict__", None)
        if not isinstance(namespace, dict):
            continue
        for name in ALWAYS_BLOCKED + SELECTIVE:
            fn = namespace.get(name)
            if callable(fn) and not getattr(fn, "_fetovision_guard", False):
                try:
                    setattr(module, name, _wrap(name, fn))
                    patched += 1
                except (AttributeError, TypeError):
                    pass
    return patched
