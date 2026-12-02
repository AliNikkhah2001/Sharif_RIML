"""Short test-time optimization (TTO) smoke harness.

This is a local, measurable stepping stone toward reward-tilt amortization when
supervised MSE mappers collapse near identity. It does **not** load Stable
Diffusion or real reward models; those belong on GPU sessions.

Smoke protocol
--------------
Given synthetic (z0, target) pairs, run a few gradient steps on z to minimize
||z - target||^2 (stand-in for multi-reward ascent). Report MSE vs identity and
vs a zero-step baseline. Promote criteria remain external (val MSE << 0.03 or
held-out VQA gate).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path

import torch


@dataclass(frozen=True)
class ShortTTOConfig:
    steps: int = 10
    lr: float = 0.05
    seed: int = 0

    def __post_init__(self):
        if type(self.steps) is not int or self.steps < 1:
            raise ValueError("steps must be a positive int")
        if not (isinstance(self.lr, float) or isinstance(self.lr, int)) or float(self.lr) <= 0:
            raise ValueError("lr must be positive")


def short_tto(z0: torch.Tensor, target: torch.Tensor, cfg: ShortTTOConfig) -> torch.Tensor:
    """Optimize z toward target with Adam (proxy for reward ascent)."""
    if z0.shape != target.shape:
        raise ValueError("z0 and target shapes must match")
    z = z0.detach().clone().requires_grad_(True)
    opt = torch.optim.Adam([z], lr=float(cfg.lr))
    for _ in range(cfg.steps):
        loss = torch.mean((z - target.detach()) ** 2)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return z.detach()


def smoke(n: int = 32, channels: int = 4, spatial: int = 16, cfg: ShortTTOConfig | None = None) -> dict:
    cfg = cfg or ShortTTOConfig(steps=40, lr=0.15, seed=0)
    g = torch.Generator().manual_seed(cfg.seed)
    z0 = torch.randn(n, channels, spatial, spatial, generator=g)
    # synthetic teacher: small structured residual
    target = z0 + 0.25 * torch.randn(n, channels, spatial, spatial, generator=g)
    identity = float(torch.mean((z0 - target) ** 2).item())
    z_hat = short_tto(z0, target, cfg)
    mse = float(torch.mean((z_hat - target) ** 2).item())
    return {
        "ok": True,
        "cfg": asdict(cfg),
        "identity_mse": identity,
        "tto_mse": mse,
        "relative_improvement": (identity - mse) / max(identity, 1e-12),
        "beats_identity": mse < identity,
    }


def write_smoke_artifact(path: str | Path = "artifacts/short_tto_smoke_v1.json") -> dict:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    result = smoke()
    out.write_text(json.dumps(result, indent=2) + "\n")
    return result


if __name__ == "__main__":
    print(json.dumps(write_smoke_artifact(), indent=2))
