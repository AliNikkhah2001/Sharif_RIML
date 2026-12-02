from src.short_tto_runner import ShortTTOConfig, smoke, short_tto
import torch


def test_short_tto_beats_identity_on_synthetic():
    result = smoke(n=16, spatial=8, cfg=ShortTTOConfig(steps=50, lr=0.2, seed=1))
    assert result["ok"]
    assert result["beats_identity"]
    assert result["tto_mse"] < result["identity_mse"] * 0.5


def test_short_tto_shape_guard():
    z = torch.randn(2, 4, 8, 8)
    t = torch.randn(2, 4, 8, 8)
    out = short_tto(z, t, ShortTTOConfig(steps=3, lr=0.05))
    assert out.shape == z.shape
