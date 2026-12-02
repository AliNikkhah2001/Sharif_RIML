"""HyperNoise-style residual noise modulator scaffold.

This is an implementation candidate for the post-scale method pivot, not a trained
or promoted model. It mirrors the residual form ``z_hat = z + f_phi(z [, e])``
discussed in Noise Hypernetworks / HyperNoise, adapted to our latent layout.

Do not treat presence of this module as experimental success.
"""
from __future__ import annotations

import torch
from torch import nn


class ResidualNoiseModulator(nn.Module):
    """Tiny residual MLP on flattened latent (optionally FiLM-conditioned)."""

    def __init__(self, latent_dim: int = 4 * 64 * 64, cond_dim: int = 0, width: int = 256):
        super().__init__()
        if latent_dim <= 0 or width <= 0:
            raise ValueError("latent_dim and width must be positive")
        self.latent_dim = latent_dim
        self.cond_dim = cond_dim
        in_dim = latent_dim + cond_dim
        self.net = nn.Sequential(
            nn.Linear(in_dim, width),
            nn.SiLU(),
            nn.Linear(width, width),
            nn.SiLU(),
            nn.Linear(width, latent_dim),
        )
        # Start near identity residual (HyperNoise-friendly init).
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, z: torch.Tensor, cond: torch.Tensor | None = None) -> torch.Tensor:
        if z.ndim != 2 or z.shape[1] != self.latent_dim:
            raise ValueError(f"expected z shape [B,{self.latent_dim}]")
        if self.cond_dim:
            if cond is None or cond.ndim != 2 or cond.shape[0] != z.shape[0] or cond.shape[1] != self.cond_dim:
                raise ValueError("cond required with shape [B,cond_dim]")
            x = torch.cat([z, cond], dim=1)
        else:
            if cond is not None:
                raise ValueError("cond provided but cond_dim=0")
            x = z
        return z + self.net(x)


class ConvResidualHyperNoise(nn.Module):
    """Spatial residual modulator with FiLM text conditioning (SD latent layout).

    Implements ``z_hat = z + f_phi(z, e)`` with zero-init residual head so training
    starts at identity. Measured local run: see ``artifacts/hypernoise_local_v1/``.
    """

    def __init__(self, channels: int = 4, text_dim: int = 1024, width: int = 64):
        super().__init__()
        if channels <= 0 or text_dim <= 0 or width <= 0:
            raise ValueError("channels, text_dim, and width must be positive")
        self.channels = channels
        self.text_dim = text_dim
        self.film = nn.Sequential(
            nn.Linear(text_dim, width * 2),
            nn.SiLU(),
            nn.Linear(width * 2, channels * 2),
        )
        self.enc = nn.Sequential(
            nn.Conv2d(channels, width, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(width, width, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(width, channels, 3, padding=1),
        )
        nn.init.zeros_(self.enc[-1].weight)
        nn.init.zeros_(self.enc[-1].bias)
        nn.init.zeros_(self.film[-1].weight)
        nn.init.zeros_(self.film[-1].bias)

    def forward(self, z: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        if z.ndim != 4 or z.shape[1] != self.channels:
            raise ValueError(f"expected z shape [B,{self.channels},H,W]")
        if cond.ndim != 2 or cond.shape[0] != z.shape[0] or cond.shape[1] != self.text_dim:
            raise ValueError(f"expected cond shape [B,{self.text_dim}]")
        gamma, beta = self.film(cond).chunk(2, dim=1)
        gamma = gamma.unsqueeze(-1).unsqueeze(-1)
        beta = beta.unsqueeze(-1).unsqueeze(-1)
        delta = self.enc(z)
        delta = delta * (1 + gamma) + beta
        return z + delta


def smoke(device: str = "cpu") -> dict:
    m = ResidualNoiseModulator(latent_dim=64, cond_dim=8, width=32).to(device)
    z = torch.randn(2, 64, device=device)
    e = torch.randn(2, 8, device=device)
    out = m(z, e)
    conv = ConvResidualHyperNoise(channels=4, text_dim=16, width=8).to(device)
    z4 = torch.randn(2, 4, 8, 8, device=device)
    e4 = torch.randn(2, 16, device=device)
    out4 = conv(z4, e4)
    return {
        "ok": True,
        "shape": list(out.shape),
        "near_identity_mse": float(torch.mean((out - z) ** 2).item()),
        "conv_shape": list(out4.shape),
        "conv_near_identity_mse": float(torch.mean((out4 - z4) ** 2).item()),
    }
