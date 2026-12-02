"""Tiny synthetic smoke test for conditional initial-noise mapping models.

This is software validation only: it does not implement ReNO, a production
text encoder, SD-Turbo, or the official T2I-CompBench evaluator.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
from torch import nn
import torch.nn.functional as F


class ResidualMapper(nn.Module):
    """Prompt-conditioned residual CNN: predict a correction to initial noise."""

    def __init__(self, channels: int, text_dim: int, width: int = 16) -> None:
        super().__init__()
        self.in_conv = nn.Conv2d(channels + text_dim, width, 3, padding=1)
        self.block = nn.Sequential(
            nn.SiLU(), nn.Conv2d(width, width, 3, padding=1), nn.SiLU(),
            nn.Conv2d(width, width, 3, padding=1),
        )
        self.out_conv = nn.Conv2d(width, channels, 3, padding=1)

    def forward(self, noise: torch.Tensor, text: torch.Tensor) -> torch.Tensor:
        cond = text[:, :, None, None].expand(-1, -1, noise.shape[-2], noise.shape[-1])
        h = self.in_conv(torch.cat([noise, cond], dim=1))
        return noise + self.out_conv(h + self.block(h))


class ConditionalVAE(nn.Module):
    """Small convolutional CVAE over synthetic noise corrections."""

    def __init__(self, channels: int, text_dim: int, latent_dim: int = 8, width: int = 16) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(2 * channels + text_dim, width, 3, padding=1), nn.SiLU(),
            nn.Conv2d(width, width, 3, stride=2, padding=1), nn.SiLU(),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
        )
        self.mu = nn.Linear(width, latent_dim)
        self.logvar = nn.Linear(width, latent_dim)
        self.decoder = nn.Sequential(
            nn.Conv2d(channels + text_dim + latent_dim, width, 3, padding=1), nn.SiLU(),
            nn.Conv2d(width, width, 3, padding=1), nn.SiLU(),
            nn.Conv2d(width, channels, 3, padding=1),
        )
        self.latent_dim = latent_dim

    def encode(self, noise: torch.Tensor, delta: torch.Tensor, text: torch.Tensor):
        cond = text[:, :, None, None].expand(-1, -1, noise.shape[-2], noise.shape[-1])
        h = self.encoder(torch.cat([noise, delta, cond], dim=1))
        return self.mu(h), self.logvar(h).clamp(-10.0, 10.0)

    def decode(self, noise: torch.Tensor, text: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        h, w = noise.shape[-2:]
        cond = text[:, :, None, None].expand(-1, -1, h, w)
        z_map = z[:, :, None, None].expand(-1, -1, h, w)
        return self.decoder(torch.cat([noise, cond, z_map], dim=1))

    def forward(self, noise: torch.Tensor, delta: torch.Tensor, text: torch.Tensor):
        mu, logvar = self.encode(noise, delta, text)
        z = mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)
        return self.decode(noise, text, z), mu, logvar

    def sample(self, noise: torch.Tensor, text: torch.Tensor) -> torch.Tensor:
        z = torch.randn(noise.shape[0], self.latent_dim, device=noise.device, dtype=noise.dtype)
        return self.decode(noise, text, z)


class ConditionalNoiseDiffusion(nn.Module):
    """Compact conditional epsilon-predictor and DDIM-style sampler."""

    def __init__(self, channels: int, text_dim: int, width: int = 16, train_steps: int = 16) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(2 * channels + text_dim + 1, width, 3, padding=1), nn.SiLU(),
            nn.Conv2d(width, width, 3, padding=1), nn.SiLU(),
            nn.Conv2d(width, width, 3, padding=1), nn.SiLU(),
            nn.Conv2d(width, channels, 3, padding=1),
        )
        self.train_steps = train_steps
        if train_steps < 2:
            raise ValueError("train_steps must be at least 2")
        # Cosine cumulative schedule with a small nonzero terminal alpha: the
        # terminal training distribution is close to the sampler's N(0, I).
        times = torch.linspace(0, 1, train_steps + 1)
        cumulative = torch.cos((times + 0.008) / 1.008 * torch.pi / 2).square()
        cumulative = cumulative / cumulative[0]
        beta = (1 - cumulative[1:] / cumulative[:-1]).clamp(max=0.999)
        self.register_buffer("alpha_bar", torch.cumprod(1.0 - beta, dim=0))

    def predict_noise(self, noisy_delta: torch.Tensor, noise: torch.Tensor,
                      text: torch.Tensor, timestep: torch.Tensor) -> torch.Tensor:
        h, w = noise.shape[-2:]
        cond = text[:, :, None, None].expand(-1, -1, h, w)
        t = (timestep.float() / self.train_steps)[:, None, None, None].expand(-1, 1, h, w)
        return self.net(torch.cat([noisy_delta, noise, cond, t], dim=1))

    def sample(self, noise: torch.Tensor, text: torch.Tensor, sample_steps: int = 4) -> torch.Tensor:
        if not 1 <= sample_steps <= self.train_steps:
            raise ValueError("sample_steps must be between 1 and train_steps")
        x = torch.randn_like(noise)
        indices = torch.linspace(self.train_steps - 1, 0, sample_steps, device=noise.device).round().long()
        for i, index in enumerate(indices):
            t = torch.full((noise.shape[0],), int(index), device=noise.device, dtype=torch.long)
            eps = self.predict_noise(x, noise, text, t)
            a_t = self.alpha_bar[index]
            x0 = (x - torch.sqrt(1.0 - a_t) * eps) / torch.sqrt(a_t)
            if i + 1 == len(indices):
                x = x0
            else:
                a_prev = self.alpha_bar[indices[i + 1]]
                x = torch.sqrt(a_prev) * x0 + torch.sqrt(1.0 - a_prev) * eps
        return x


def make_synthetic_pairs(seed: int = 41, count: int = 24, channels: int = 4,
                         height: int = 64, width: int = 64, text_dim: int = 6):
    """Create deterministic toy pairs; not a proxy for learned real teacher targets."""
    generator = torch.Generator(device="cpu").manual_seed(seed)
    noise = torch.randn(count, channels, height, width, generator=generator)
    text = torch.randn(count, text_dim, generator=generator)
    scale = text[:, :channels].tanh()[:, :, None, None]
    delta = 0.05 * scale + 0.02 * torch.randn(noise.shape, generator=generator)
    return noise, text, delta


def _finite_tensor(x: torch.Tensor) -> bool:
    return bool(torch.isfinite(x).all().item())


def run_smoke(output_path: str | Path, seed: int = 41) -> dict[str, Any]:
    """Run one tiny CPU training update and inference for each required family."""
    torch.manual_seed(seed)
    device = torch.device("cpu")
    noise, text, delta = make_synthetic_pairs(seed=seed)
    batch = slice(0, 8)
    z, p, target = noise[batch], text[batch], delta[batch]
    channels, text_dim = z.shape[1], p.shape[1]
    results: dict[str, Any] = {
        "status": "PASS",
        "scope": "synthetic CPU software smoke test only; not research evidence",
        "research_result": False,
        "seed": seed,
        "device": str(device),
        "synthetic_input_shape": list(z.shape),
        "text_condition_shape": list(p.shape),
        "models": {},
    }

    m1 = ResidualMapper(channels, text_dim).to(device)
    opt1 = torch.optim.Adam(m1.parameters(), lr=1e-3)
    pred1 = m1(z, p)
    loss1 = F.mse_loss(pred1 - z, target)
    opt1.zero_grad(set_to_none=True)
    loss1.backward()
    opt1.step()
    pred1 = m1(z, p)
    assert pred1.shape == z.shape and _finite_tensor(pred1) and _finite_tensor(loss1)
    results["models"]["M1_residual_cnn"] = {"output_shape": list(pred1.shape), "finite_loss": True, "optimizer_step": True}

    m2 = ConditionalVAE(channels, text_dim).to(device)
    opt2 = torch.optim.Adam(m2.parameters(), lr=1e-3)
    pred2, mu, logvar = m2(z, target, p)
    recon = F.mse_loss(pred2, target)
    kl = -0.5 * torch.mean(1.0 + logvar - mu.square() - logvar.exp())
    loss2 = recon + 1e-3 * kl
    opt2.zero_grad(set_to_none=True)
    loss2.backward()
    opt2.step()
    sample2 = m2.sample(z, p)
    assert sample2.shape == z.shape and _finite_tensor(sample2) and _finite_tensor(loss2)
    results["models"]["M2_conditional_vae"] = {"output_shape": list(sample2.shape), "finite_loss": True, "optimizer_step": True, "finite_kl": _finite_tensor(kl)}

    m3 = ConditionalNoiseDiffusion(channels, text_dim).to(device)
    opt3 = torch.optim.Adam(m3.parameters(), lr=1e-3)
    t = torch.randint(0, m3.train_steps, (z.shape[0],), device=device)
    eps = torch.randn_like(target)
    a = m3.alpha_bar[t][:, None, None, None]
    noisy = torch.sqrt(a) * target + torch.sqrt(1.0 - a) * eps
    eps_pred = m3.predict_noise(noisy, z, p, t)
    loss3 = F.mse_loss(eps_pred, eps)
    opt3.zero_grad(set_to_none=True)
    loss3.backward()
    opt3.step()
    sample3 = m3.sample(z[:2], p[:2], sample_steps=4)
    assert sample3.shape == z[:2].shape and _finite_tensor(sample3) and _finite_tensor(loss3)
    results["models"]["M3_conditional_diffusion"] = {"output_shape": list(sample3.shape), "finite_loss": True, "optimizer_step": True, "sampling_steps": 4}

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    assert json.loads(out.read_text(encoding="utf-8")) == results
    results["artifact_path"] = str(out)
    return results
