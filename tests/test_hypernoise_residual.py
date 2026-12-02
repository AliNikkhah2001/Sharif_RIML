from src.hypernoise_residual import ResidualNoiseModulator, smoke


def test_smoke_near_identity():
    out = smoke()
    assert out["ok"] is True
    assert out["shape"] == [2, 64]
    assert out["near_identity_mse"] < 1e-6


def test_rejects_bad_shapes():
    m = ResidualNoiseModulator(latent_dim=16, cond_dim=0, width=8)
    try:
        import torch
        m(torch.randn(2, 8))
        assert False, "expected ValueError"
    except ValueError:
        pass
