"""Software-contract tests for synthetic noise-mapper scaffolding only."""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from noise_mapper_smoke import (
    ConditionalNoiseDiffusion,
    ConditionalVAE,
    ResidualMapper,
    make_synthetic_pairs,
)


def test_synthetic_pairs_are_reproducible_and_shaped():
    first = make_synthetic_pairs(seed=13, count=3, height=8, width=8)
    second = make_synthetic_pairs(seed=13, count=3, height=8, width=8)
    assert all(torch.equal(a, b) for a, b in zip(first, second))
    noise, text, delta = first
    assert noise.shape == delta.shape == (3, 4, 8, 8)
    assert text.shape == (3, 6)
    assert torch.isfinite(noise).all() and torch.isfinite(text).all() and torch.isfinite(delta).all()


def test_residual_mapper_backward_and_output_shape():
    noise = torch.randn(2, 4, 16, 16)
    text = torch.randn(2, 6)
    target_delta = torch.randn_like(noise)
    model = ResidualMapper(channels=4, text_dim=6, width=8)
    predicted_noise = model(noise, text)
    loss = torch.nn.functional.mse_loss(predicted_noise - noise, target_delta)
    loss.backward()
    assert predicted_noise.shape == noise.shape
    assert torch.isfinite(loss)
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


def test_cvae_train_and_prior_sampling_paths():
    noise = torch.randn(2, 4, 16, 16)
    text = torch.randn(2, 6)
    delta = torch.randn_like(noise)
    model = ConditionalVAE(channels=4, text_dim=6, latent_dim=4, width=8)
    reconstructed, mu, logvar = model(noise, delta, text)
    loss = torch.nn.functional.mse_loss(reconstructed, delta) + 1e-3 * (
        -0.5 * (1 + logvar - mu.square() - logvar.exp()).mean()
    )
    loss.backward()
    sampled = model.sample(noise, text)
    assert reconstructed.shape == sampled.shape == delta.shape
    assert torch.isfinite(loss) and torch.isfinite(sampled).all()


def test_diffusion_training_and_step_count_inference_paths():
    noise = torch.randn(2, 4, 16, 16)
    text = torch.randn(2, 6)
    target = torch.randn_like(noise)
    model = ConditionalNoiseDiffusion(channels=4, text_dim=6, width=8, train_steps=8)
    assert model.alpha_bar[-1] < 1e-4
    assert torch.all(model.alpha_bar[1:] < model.alpha_bar[:-1])
    timestep = torch.tensor([0, 7])
    epsilon = torch.randn_like(target)
    alpha = model.alpha_bar[timestep][:, None, None, None]
    noisy = alpha.sqrt() * target + (1 - alpha).sqrt() * epsilon
    prediction = model.predict_noise(noisy, noise, text, timestep)
    loss = torch.nn.functional.mse_loss(prediction, epsilon)
    loss.backward()
    assert prediction.shape == target.shape and torch.isfinite(loss)
    for steps in (1, 2, 4, 8):
        generated = model.sample(noise[:1], text[:1], sample_steps=steps)
        assert generated.shape == noise[:1].shape
        assert torch.isfinite(generated).all()
