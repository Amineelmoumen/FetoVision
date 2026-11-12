"""Un export invalide doit être refusé et préserver les modèles déjà installés."""
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pytest
import torch

from fetovision_ai import export_onnx


@pytest.mark.parametrize("marker", [None, False, "true", 1])
def test_checkpoint_requires_explicit_from_scratch_provenance(tmp_path, marker):
    checkpoint = tmp_path / "best.pt"
    payload = {} if marker is None else {"trained_from_scratch": marker}
    torch.save(payload, checkpoint)
    with pytest.raises(ValueError, match="provenance from scratch"):
        export_onnx.load_checkpoint(checkpoint)


@pytest.fixture()
def fake_export(monkeypatch):
    checkpoint = {
        "task": "hc18", "model_name": "unet", "input_height": 4, "input_width": 6,
        "trained_from_scratch": True,
    }
    monkeypatch.setattr(export_onnx, "load_checkpoint", lambda path: (torch.nn.Identity().eval(), checkpoint))

    def write_model(model, dummy, path, opset):
        Path(path).write_bytes(b"new model")
        return "test"

    monkeypatch.setattr(export_onnx, "_torch_to_onnx", write_model)
    return checkpoint


@pytest.mark.parametrize("failure", ["difference", "nan", "infinity", "shape", "batch"])
def test_invalid_export_preserves_existing_model_and_metadata(tmp_path, monkeypatch, fake_export, failure):
    output = tmp_path / "onnx"
    output.mkdir()
    model = output / "hc18_unet.onnx"
    meta = model.with_suffix(".json")
    model.write_bytes(b"existing model")
    meta.write_text('{"existing": true}', encoding="utf-8")

    class InvalidSession:
        def __init__(self, *args, **kwargs):
            pass

        def run(self, outputs, inputs):
            x = inputs["image"].copy()
            if failure == "difference":
                x += 0.1
            elif failure == "nan":
                x[:] = np.nan
            elif failure == "infinity":
                x[:] = np.inf
            elif failure == "shape" or (failure == "batch" and len(x) > 1):
                x = x[:0]
            return [x]

    monkeypatch.setattr(ort, "InferenceSession", InvalidSession)
    with pytest.raises(ValueError, match="Export ONNX refusé"):
        export_onnx.export(tmp_path / "best.pt", output)
    assert model.read_bytes() == b"existing model"
    assert json.loads(meta.read_text(encoding="utf-8")) == {"existing": True}
    assert sorted(p.name for p in output.iterdir()) == ["hc18_unet.json", "hc18_unet.onnx"]


def test_valid_export_checks_dynamic_batches_and_publishes_pair(tmp_path, monkeypatch, fake_export):
    batches = []

    class ValidSession:
        def __init__(self, *args, **kwargs):
            pass

        def run(self, outputs, inputs):
            x = inputs["image"]
            batches.append(len(x))
            return [x.copy()]

    monkeypatch.setattr(ort, "InferenceSession", ValidSession)
    model = export_onnx.export(tmp_path / "best.pt", tmp_path / "onnx")
    assert batches == [1, 3]
    assert model.read_bytes() == b"new model"
    meta = json.loads(model.with_suffix(".json").read_text(encoding="utf-8"))
    assert meta["trained_from_scratch"] is True
    assert meta["max_abs_diff_vs_torch"] == 0
    assert meta["input_height"] == 4 and meta["input_width"] == 6
