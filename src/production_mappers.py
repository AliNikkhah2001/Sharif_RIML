"""Conditional latent mappers. Inputs are frozen text embeddings, not raw prompts.

All public inference methods return the *mapped latent*, not the correction.
The correction normalizer is fitted on training targets only. These small
architectures are candidates, not a finalized research protocol.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from numbers import Real

import torch
from torch import nn
import torch.nn.functional as F


@dataclass(frozen=True)
class MapperConfig:
    kind: str
    channels: int
    text_dim: int
    width: int = 32
    latent_dim: int = 16
    diffusion_steps: int = 100
    beta_kl: float = 0.001
    kl_warmup_steps: int = 100
    token_dim: int = 0
    attention_heads: int = 1
    routing_blocks: int = 0
    no_prompt: bool = False
    # Stacked FiLM residual blocks at each resolution (1 matches historical checkpoints).
    depth: int = 1
    # Extra weight on 1 - cosine(pred_delta, target_delta) for M1; 0 preserves historical MSE-only.
    cosine_weight: float = 0.0
    # Extra weight on predicted-x0 vs true normalized delta for M3 (helps DDIM stay on-manifold).
    x0_weight: float = 0.0
    # Zero-init the CNN output conv so training starts at identity (residual learning).
    zero_init_output: bool = False

    def __post_init__(self):
        if self.kind not in {"m1", "m2", "m3"}:
            raise ValueError("kind must be m1, m2 or m3")
        for name in ("channels", "text_dim", "width", "latent_dim"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if type(self.diffusion_steps) is not int or self.diffusion_steps < 2:
            raise ValueError("diffusion_steps must be an integer of at least two")
        if type(self.kl_warmup_steps) is not int or self.kl_warmup_steps < 0:
            raise ValueError("kl_warmup_steps must be a nonnegative integer")
        if isinstance(self.beta_kl, bool) or not isinstance(self.beta_kl, Real) or not math.isfinite(self.beta_kl) or self.beta_kl < 0:
            raise ValueError("beta_kl must be finite and nonnegative")
        if type(self.routing_blocks) is not int or self.routing_blocks not in (0, 1, 2):
            raise ValueError("routing_blocks must be 0, 1 or 2")
        if type(self.token_dim) is not int or self.token_dim < 0:
            raise ValueError("token_dim must be nonnegative")
        if type(self.attention_heads) is not int or self.attention_heads < 1 or self.width % self.attention_heads:
            raise ValueError("attention_heads must divide width")
        if type(self.no_prompt) is not bool:
            raise ValueError("no_prompt must be boolean")
        if type(self.depth) is not int or self.depth < 1 or self.depth > 8:
            raise ValueError("depth must be an integer in [1, 8]")
        if isinstance(self.cosine_weight, bool) or not isinstance(self.cosine_weight, Real) or not math.isfinite(self.cosine_weight) or self.cosine_weight < 0:
            raise ValueError("cosine_weight must be finite and nonnegative")
        if isinstance(self.x0_weight, bool) or not isinstance(self.x0_weight, Real) or not math.isfinite(self.x0_weight) or self.x0_weight < 0:
            raise ValueError("x0_weight must be finite and nonnegative")
        if type(self.zero_init_output) is not bool:
            raise ValueError("zero_init_output must be boolean")
        if self.routing_blocks and (self.kind != 'm1' or not self.token_dim or self.no_prompt):
            raise ValueError("token routing requires prompted M1 and positive token_dim")
        if not self.routing_blocks and self.token_dim:
            raise ValueError("token_dim requires token routing")
        if self.no_prompt and self.kind != 'm1':
            raise ValueError("no_prompt control is only supported for M1")


def _randn(shape, ref, generator):
    if generator is None:
        raise ValueError("a device-matched explicit torch.Generator is required")
    # MapperTrainer keeps the MPS loss RNG on CPU (MPS Generator is flaky).
    # Sample on the generator's device, then cast/move to the tensor device.
    gen_device = generator.device if hasattr(generator, "device") else torch.device("cpu")
    noise = torch.randn(shape, device=gen_device, dtype=torch.float32, generator=generator)
    return noise.to(device=ref.device, dtype=ref.dtype)


class FiLMBlock(nn.Module):
    def __init__(self, width, cond_dim):
        super().__init__()
        groups = math.gcd(width, 8)
        self.norm1 = nn.GroupNorm(groups, width)
        self.norm2 = nn.GroupNorm(groups, width)
        self.conv1 = nn.Conv2d(width, width, 3, padding=1)
        self.conv2 = nn.Conv2d(width, width, 3, padding=1)
        self.film = nn.Linear(cond_dim, 2 * width)

    def forward(self, x, cond):
        scale, shift = self.film(cond).chunk(2, dim=1)
        h = self.norm1(x) * (1 + scale[:, :, None, None]) + shift[:, :, None, None]
        h = self.conv1(F.silu(h))
        return x + self.conv2(F.silu(self.norm2(h)))


class TokenRouting(nn.Module):
    """Spatial queries attend to valid contextual text tokens at low resolution."""
    def __init__(self, width, token_dim, heads):
        super().__init__()
        self.attention = nn.MultiheadAttention(width, heads, kdim=token_dim, vdim=token_dim, batch_first=True)

    def forward(self, h, tokens, mask):
        b, c, height, width = h.shape
        query = h.flatten(2).transpose(1, 2)
        routed, _ = self.attention(query, tokens, tokens, key_padding_mask=~mask, need_weights=False)
        return h + routed.transpose(1, 2).reshape(b, c, height, width)


class ConditionalCNN(nn.Module):
    """Compact multiresolution FiLM CNN, with a skip connection."""
    def __init__(self, in_channels, out_channels, width, cond_dim, token_dim=0, heads=1, routing_blocks=0, depth=1):
        super().__init__()
        if type(depth) is not int or depth < 1:
            raise ValueError("depth must be a positive integer")
        self.depth = depth
        self.input = nn.Conv2d(in_channels, width, 3, padding=1)
        # depth==1 keeps historical module names (high/low) so old checkpoints load.
        if depth == 1:
            self.high = FiLMBlock(width, cond_dim)
            self.low = FiLMBlock(width, cond_dim)
        else:
            self.high = nn.ModuleList(FiLMBlock(width, cond_dim) for _ in range(depth))
            self.low = nn.ModuleList(FiLMBlock(width, cond_dim) for _ in range(depth))
        self.down = nn.Conv2d(width, width, 3, stride=2, padding=1)
        self.routing = nn.ModuleList(TokenRouting(width, token_dim, heads) for _ in range(routing_blocks))
        self.merge = nn.Conv2d(2 * width, width, 3, padding=1)
        self.output = nn.Conv2d(width, out_channels, 3, padding=1)

    def zero_output(self):
        nn.init.zeros_(self.output.weight)
        if self.output.bias is not None:
            nn.init.zeros_(self.output.bias)

    def forward(self, x, cond, tokens=None, mask=None):
        h = self.input(x)
        if self.depth == 1:
            h = self.high(h, cond)
            low = self.low(self.down(h), cond)
        else:
            for block in self.high:
                h = block(h, cond)
            low = self.down(h)
            for block in self.low:
                low = block(low, cond)
        for block in self.routing:
            low = block(low, tokens, mask)
        low = F.interpolate(low, size=h.shape[-2:], mode="nearest")
        return self.output(F.silu(self.merge(torch.cat((h, low), dim=1))))


class LatentMapper(nn.Module):
    def __init__(self, config: MapperConfig):
        super().__init__()
        self.config = config
        c, d, w = config.channels, config.text_dim, config.width
        self.register_buffer("delta_mean", torch.tensor(0.0))
        self.register_buffer("delta_std", torch.tensor(1.0))
        if config.kind == "m1":
            self.net = ConditionalCNN(c, c, w, d, config.token_dim, config.attention_heads, config.routing_blocks, config.depth)
            if config.zero_init_output:
                self.net.zero_output()
        elif config.kind == "m2":
            self.encoder = ConditionalCNN(2 * c, w, w, d, depth=config.depth)
            self.posterior = nn.Linear(w, 2 * config.latent_dim)
            self.decoder = ConditionalCNN(c, c, w, d + config.latent_dim, depth=config.depth)
            if config.zero_init_output:
                self.decoder.zero_output()
        else:
            self.net = ConditionalCNN(2 * c, c, w, d + 1, depth=config.depth)
            if config.zero_init_output:
                self.net.zero_output()
            times = torch.linspace(0, 1, config.diffusion_steps + 1, dtype=torch.float64)
            cumulative = torch.cos((times + 0.008) / 1.008 * math.pi / 2).square()
            cumulative = cumulative / cumulative[0]
            beta = (1 - cumulative[1:] / cumulative[:-1]).clamp(1e-8, 0.999)
            # Unclamped cosine ends near 1e-7; DDIM x0 = (x-…)/sqrt(a) then explodes under
            # any epsilon error (selected historical M3 val MSE ~1e3). Keep terminal SNR finite.
            alpha_bar = torch.cumprod(1 - beta, dim=0).float().clamp(min=1e-3)
            self.register_buffer("alpha_bar", alpha_bar)

    def _check(self, z, text, target=None):
        if z.ndim != 4 or z.shape[1] != self.config.channels or min(z.shape) < 1:
            raise ValueError("z must have shape [batch, channels, height, width]")
        if text.ndim != 2 or text.shape != (z.shape[0], self.config.text_dim):
            raise ValueError("text must have shape [batch, text_dim]")
        if not z.is_floating_point() or text.dtype != z.dtype or text.device != z.device:
            raise ValueError("z and text must share floating dtype and device")
        if target is not None and (target.shape != z.shape or target.dtype != z.dtype or target.device != z.device):
            raise ValueError("target must match z shape, dtype and device")
        if not torch.isfinite(z).all() or not torch.isfinite(text).all() or (target is not None and not torch.isfinite(target).all()):
            raise ValueError("inputs must be finite")

    def _conditioning(self, z, text, tokens, mask):
        if self.config.routing_blocks:
            if tokens is None or mask is None or tokens.ndim != 3 or tokens.shape[0] != z.shape[0] or tokens.shape[1] < 1 or tokens.shape[2] != self.config.token_dim:
                raise ValueError("tokens must have shape [batch, length, token_dim]")
            if mask.shape != tokens.shape[:2] or mask.dtype != torch.bool or mask.device != z.device:
                raise ValueError("mask must be boolean [batch, length] on the input device")
            if tokens.dtype != z.dtype or tokens.device != z.device or not torch.isfinite(tokens).all():
                raise ValueError("tokens must be finite and match input dtype and device")
            if not mask.any(dim=1).all():
                raise ValueError("each prompt needs at least one unmasked token")
        elif tokens is not None or mask is not None:
            raise ValueError("tokens and mask require token routing")
        return torch.zeros_like(text) if self.config.no_prompt else text

    def set_normalization(self, mean, std):
        if not math.isfinite(float(mean)) or not math.isfinite(float(std)) or float(std) <= 0:
            raise ValueError("normalization must be finite with positive std")
        self.delta_mean.fill_(float(mean))
        self.delta_std.fill_(float(std))

    def _posterior(self, z, delta, text):
        h = self.encoder(torch.cat((z, delta), dim=1), text).mean(dim=(2, 3))
        mu, logvar = self.posterior(h).chunk(2, dim=1)
        return mu, logvar.clamp(-10, 10)

    def predict_epsilon(self, noisy, z, text, t):
        if t.shape != (z.shape[0],) or t.dtype != torch.long or torch.any(t < 0) or torch.any(t >= self.config.diffusion_steps):
            raise ValueError("invalid diffusion timestep")
        cond = torch.cat((text, (t.to(text.dtype) / (self.config.diffusion_steps - 1))[:, None]), dim=1)
        return self.net(torch.cat((noisy, z), dim=1), cond)

    def loss(self, z, text, target, *, generator, step=0, tokens=None, mask=None):
        """Training objective; target is optimized latent, not delta."""
        self._check(z, text, target)
        text = self._conditioning(z, text, tokens, mask)
        if self.config.kind in {"m2", "m3"} and generator is None:
            raise ValueError("a device-matched explicit torch.Generator is required")
        delta = (target - z - self.delta_mean) / self.delta_std
        if self.config.kind == "m1":
            prediction = self.net(z, text, tokens, mask)
            recon = F.mse_loss(prediction, delta)
            metrics = {"reconstruction": recon.detach()}
            if self.config.cosine_weight:
                cosine = 1 - F.cosine_similarity(prediction.flatten(1), delta.flatten(1), dim=1).mean()
                metrics["cosine"] = cosine.detach()
                return recon + self.config.cosine_weight * cosine, metrics
            return recon, metrics
        if self.config.kind == "m2":
            mu, logvar = self._posterior(z, delta, text)
            u = mu + (0.5 * logvar).exp() * _randn(mu.shape, mu, generator)
            prediction = self.decoder(z, torch.cat((text, u), dim=1))
            recon = F.mse_loss(prediction, delta)
            # Sum over latent dimensions, mean over batch; reconstruction is per element.
            kl = (-0.5 * (1 + logvar - mu.square() - logvar.exp()).sum(dim=1)).mean()
            warmup = self.config.kl_warmup_steps
            weight = self.config.beta_kl * (min(1.0, (step + 1) / warmup) if warmup else 1.0)
            metrics = {"reconstruction": recon.detach(), "kl": kl.detach()}
            loss = recon + weight * kl
            if self.config.cosine_weight:
                cosine = 1 - F.cosine_similarity(prediction.flatten(1), delta.flatten(1), dim=1).mean()
                metrics["cosine"] = cosine.detach()
                loss = loss + self.config.cosine_weight * cosine
            return loss, metrics
        # Match _randn: sample with the generator's device (CPU on MPS trainers), then move.
        gen_device = generator.device if hasattr(generator, "device") else torch.device("cpu")
        t = torch.randint(
            self.config.diffusion_steps, (z.shape[0],), device=gen_device, generator=generator
        ).to(device=z.device)
        eps = _randn(delta.shape, delta, generator)
        a = self.alpha_bar[t, None, None, None]
        noisy = a.sqrt() * delta + (1 - a).sqrt() * eps
        eps_pred = self.predict_epsilon(noisy, z, text, t)
        mse = F.mse_loss(eps_pred, eps)
        metrics = {"epsilon_mse": mse.detach()}
        loss = mse
        if self.config.x0_weight:
            x0_pred = (noisy - (1 - a).sqrt() * eps_pred) / a.sqrt().clamp_min(1e-3)
            x0_mse = F.mse_loss(x0_pred, delta)
            metrics["x0_mse"] = x0_mse.detach()
            loss = loss + self.config.x0_weight * x0_mse
        return loss, metrics

    @torch.no_grad()
    def map(self, z, text, *, generator=None, prior_mean=False, sample_steps=4, initial_noise=None, tokens=None, mask=None, strength=1.0):
        """Map z using only z/text. M2 prior is N(0,I); M3 uses eta=0 DDIM.

        For M3 initial_noise may be supplied for paired sampling; otherwise a
        generator is mandatory. M2 prior_mean is deterministic. Neither uses targets.
        """
        self._check(z, text)
        text = self._conditioning(z, text, tokens, mask)
        if isinstance(strength, bool) or not isinstance(strength, Real) or not math.isfinite(strength) or strength < 0:
            raise ValueError("strength must be finite and nonnegative")
        if self.config.kind == "m2" and strength != 1:
            raise ValueError("strength calibration applies to M1/M3 only")
        if self.config.kind == "m1":
            if strength == 0:
                return z.clone()
            delta = self.net(z, text, tokens, mask)
        elif self.config.kind == "m2":
            if initial_noise is not None:
                raise ValueError("initial_noise is only used by diffusion")
            shape = (z.shape[0], self.config.latent_dim)
            u = z.new_zeros(shape) if prior_mean else _randn(shape, z, generator)
            delta = self.decoder(z, torch.cat((text, u), dim=1))
        else:
            if not 1 <= sample_steps <= self.config.diffusion_steps:
                raise ValueError("sample_steps must be in [1, diffusion_steps]")
            if initial_noise is None:
                x = _randn(z.shape, z, generator)
            else:
                if initial_noise.shape != z.shape or initial_noise.device != z.device or initial_noise.dtype != z.dtype or not torch.isfinite(initial_noise).all():
                    raise ValueError("initial_noise must match z and be finite")
                x = initial_noise.clone()
            # With one step start at the terminal timestep and predict x0 directly.
            indices = torch.linspace(self.config.diffusion_steps - 1, 0, sample_steps, device=z.device).round().long()
            for i, index in enumerate(indices):
                t = torch.full((z.shape[0],), int(index), device=z.device, dtype=torch.long)
                eps = self.predict_epsilon(x, z, text, t)
                a = self.alpha_bar[index]
                x0 = (x - (1 - a).sqrt() * eps) / a.sqrt()
                # Normalized-delta units; training corrections are O(1) after whitening.
                x0 = x0.clamp(-20.0, 20.0)
                if i + 1 == len(indices):
                    x = x0
                else:
                    prev = self.alpha_bar[indices[i + 1]]
                    x = prev.sqrt() * x0 + (1 - prev).sqrt() * eps
            delta = x
        return z + strength * (delta * self.delta_std + self.delta_mean)


def create_mapper(config: MapperConfig, seed: int = 0) -> LatentMapper:
    """Initialize without consuming the caller's global CPU RNG stream."""
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        return LatentMapper(config)
