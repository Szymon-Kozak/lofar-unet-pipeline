"""Model forward shapes, latent normalisation, and checkpoint round-trip."""

from __future__ import annotations

import pytest
import torch

from lofar_unet.checkpoint import load_checkpoint, save_checkpoint
from lofar_unet.models.unet import UNet


@pytest.mark.parametrize("shape", [(64, 64), (16, 1024), (512, 128), (256, 256)])
def test_forward_shapes(shape):
    model = UNet().eval()
    x = torch.randn(1, 1, *shape)
    with torch.no_grad():
        logits, z = model(x)
    assert logits.shape == (1, 1, *shape)
    assert z.shape == (1, model.latent_dim)


def test_latent_is_unit_norm():
    model = UNet().eval()
    x = torch.randn(3, 1, 64, 64)
    with torch.no_grad():
        _, z = model(x)
        z_only = model.embed(x)
    norms = z.norm(p=2, dim=1)
    assert torch.allclose(norms, torch.ones(3), atol=1e-5)
    assert torch.equal(z_only, z)  # the decoder-free path gives the same embedding


def test_checkpoint_roundtrip(tmp_path):
    model = UNet().eval()
    meta = {
        "mode": "high_time",
        "frame_shape": [64, 64],
        "hparams": {"alpha": 0.5, "margin": 1.0},
        "calibration": {"slope": -4.0, "intercept": 2.0},
        "val_pauc": 0.9,
        "epoch": 3,
    }
    path = tmp_path / "model_test.pt"
    save_checkpoint(path, model.state_dict(), meta)

    loaded, payload, calibrator = load_checkpoint(path)  # weights_only=True internally
    assert payload["mode"] == "high_time"
    assert tuple(payload["frame_shape"]) == (64, 64)
    assert calibrator is not None
    assert 0.0 < calibrator.predict_proba(0.5) < 1.0

    x = torch.randn(1, 1, 64, 64)
    with torch.no_grad():
        out1 = model(x)
        out2 = loaded(x)
    assert torch.allclose(out1[0], out2[0], atol=1e-6)
    assert torch.allclose(out1[1], out2[1], atol=1e-6)
