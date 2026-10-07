"""Règle du projet : aucun poids pré-entraîné, et toutes les architectures fonctionnent."""
import pytest
import torch
import torchvision

from fetovision_ai.guard import PretrainedWeightsForbidden, enforce_from_scratch, looks_like_weights
from fetovision_ai.models import build_classifier, build_segmenter


def test_pretrained_weights_are_blocked():
    enforce_from_scratch()
    with pytest.raises(PretrainedWeightsForbidden):
        torchvision.models.resnet18(weights="IMAGENET1K_V1")
    with pytest.raises(PretrainedWeightsForbidden):
        torch.hub.load_state_dict_from_url("https://example.org/weights.pth")
    with pytest.raises(PretrainedWeightsForbidden):
        torch.hub.download_url_to_file("https://example.org/model.safetensors", "/tmp/x")


def test_non_weight_files_are_not_blocked():
    assert looks_like_weights("https://x/yolo26n.pt?raw=1")
    assert looks_like_weights("resnet18-f37072fd.pth")
    assert not looks_like_weights("https://x/Arial.ttf")
    assert not looks_like_weights("dataset.zip")


def test_blocked_error_is_a_connection_error():
    # les bibliothèques qui tolèrent l'absence de réseau continuent alors sans poids
    assert issubclass(PretrainedWeightsForbidden, ConnectionError)


def test_guard_is_idempotent():
    enforce_from_scratch()
    assert enforce_from_scratch() == 0


@pytest.mark.parametrize("name", ["fetonet", "resnet18", "efficientnet_b0", "densenet121", "convnext_tiny"])
def test_classifiers_forward_grayscale(name):
    model = build_classifier(name, num_classes=6, in_channels=1).eval()
    with torch.no_grad():
        out = model(torch.randn(2, 1, 96, 96))
    assert out.shape == (2, 6)


@pytest.mark.parametrize("name", ["unet", "monai_unet", "attention_unet", "unetplusplus"])
def test_segmenters_keep_resolution(name):
    model = build_segmenter(name, base_channels=8, depth=3).eval()
    with torch.no_grad():
        out = model(torch.randn(1, 1, 64, 96))
    assert out.shape == (1, 1, 64, 96)


def test_custom_unet_handles_odd_sizes():
    model = build_segmenter("unet", base_channels=8, depth=3).eval()
    with torch.no_grad():
        out = model(torch.randn(1, 1, 70, 101))
    assert out.shape == (1, 1, 70, 101)


def test_ultralytics_weights_are_blocked():
    ultralytics = pytest.importorskip("ultralytics")
    enforce_from_scratch()
    with pytest.raises(PretrainedWeightsForbidden):
        ultralytics.YOLO("modele_inexistant_fetovision.pt")
    model = ultralytics.YOLO("yolo26n.yaml")  # architecture seule : autorisé
    assert sum(p.numel() for p in model.model.parameters()) > 0
