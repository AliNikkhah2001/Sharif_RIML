"""Exploratory stochastic conditional mixture; no teacher target at inference.

The joint diagonal Gaussian mixture likelihood sums over latent coordinates.
Candidate ranking predicts teacher-latent MSE, not image quality.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math

import torch
from torch import nn
import torch.nn.functional as F

from .production_mappers import ConditionalCNN
from .mapper_sampling import derive_sample_seed


@dataclass(frozen=True)
class Path5Config:
    channels: int
    text_dim: int
    width: int = 16
    components: int = 4
    noise_std: float = 0.25
    gate_balance: float = 0.01
    rank_weight: float = 0.2

    def __post_init__(self):
        if any(type(v) is not int or v < 1 for v in (self.channels, self.text_dim, self.width, self.components)):
            raise ValueError('dimensions and components must be positive integers')
        if not all(math.isfinite(v) and v >= 0 for v in (self.noise_std, self.gate_balance, self.rank_weight)) or self.noise_std <= 0:
            raise ValueError('invalid loss parameters')


class Path5Mixture(nn.Module):
    def __init__(self, config: Path5Config):
        super().__init__()
        self.config = config
        c, k, w, d = config.channels, config.components, config.width, config.text_dim
        self.basis = ConditionalCNN(c, 2 * k * c, w, d)
        self.gate = nn.Sequential(nn.Linear(c + d, w), nn.SiLU(), nn.Linear(w, k))
        self.ranker = nn.Sequential(nn.Linear(2 * c + d, w), nn.SiLU(), nn.Linear(w, 1), nn.Softplus())
        self.register_buffer('delta_mean', torch.tensor(0.))
        self.register_buffer('delta_std', torch.tensor(1.))

    def set_normalization(self, mean, std):
        if not math.isfinite(mean) or not math.isfinite(std) or std <= 0:
            raise ValueError('invalid normalization')
        self.delta_mean.fill_(mean)
        self.delta_std.fill_(std)

    def forward(self, z, text):
        if z.ndim != 4 or z.shape[1] != self.config.channels or text.shape != (len(z), self.config.text_dim):
            raise ValueError('invalid input shape')
        if z.device != text.device or z.dtype != text.dtype or not torch.isfinite(z).all() or not torch.isfinite(text).all():
            raise ValueError('invalid inputs')
        params = self.basis(z, text).reshape(len(z), 2, self.config.components, *z.shape[1:])
        means, raw_variance = params[:, 0], params[:, 1]
        variance = F.softplus(raw_variance) + self.config.noise_std ** 2
        logits = self.gate(torch.cat((z.mean((2, 3)), text), 1))
        return means, variance, logits

    def log_prob(self, z, text, target):
        means, variance, logits = self(z, text)
        delta = (target - z - self.delta_mean) / self.delta_std
        coordinate = -0.5 * (math.log(2 * math.pi) + variance.log() + (means - delta[:, None]).square() / variance)
        component = coordinate.flatten(2).sum(2)
        return torch.logsumexp(F.log_softmax(logits, 1) + component, dim=1)

    def rank(self, z, text, delta):
        features = torch.cat((z.mean((2, 3)), text, delta.mean((2, 3))), 1)
        return self.ranker(features).squeeze(1)

    def loss(self, z, text, target, generator):
        if target.shape != z.shape or not torch.isfinite(target).all():
            raise ValueError('invalid target')
        means, variance, logits = self(z, text)
        delta = (target - z - self.delta_mean) / self.delta_std
        coordinate = -0.5 * (math.log(2 * math.pi) + variance.log() + (means - delta[:, None]).square() / variance)
        nll = -torch.logsumexp(F.log_softmax(logits, 1) + coordinate.flatten(2).sum(2), 1).mean() / z[0].numel()
        usage = logits.softmax(1).mean(0)
        balance = (usage * (usage.clamp_min(1e-8).log() + math.log(self.config.components))).sum()
        # Both component identity and perturbation are sampled from the prior.
        indices = torch.multinomial(logits.detach().softmax(1), 1, generator=generator).squeeze(1)
        chosen = means[torch.arange(len(z), device=z.device), indices].detach()
        noise = torch.randn(chosen.shape, device=z.device, dtype=z.dtype, generator=generator)
        chosen_std = variance[torch.arange(len(z), device=z.device), indices].detach().sqrt()
        candidate = chosen + chosen_std * noise
        score = self.rank(z, text, candidate)
        realized = (candidate - delta).square().flatten(1).mean(1).detach()
        rank_loss = F.mse_loss(score, realized)
        return nll + self.config.gate_balance * balance + self.config.rank_weight * rank_loss, {
            'mixture_loss': float(nll.detach()), 'gate_balance': float(balance.detach()),
            'rank_loss': float(rank_loss.detach()), 'gate_entropy': float((-(usage * usage.clamp_min(1e-8).log()).sum()).detach())}

    @torch.no_grad()
    def candidates(self, z, text, *, sample_id, seed, count, noise_scale=1.0, score_candidates=True):
        if self.training or len(z) != 1 or count < 1 or not math.isfinite(noise_scale) or noise_scale < 0:
            raise ValueError('eval mode, one example, positive count and nonnegative noise scale required')
        means, variance, logits = self(z, text)
        outputs, scores, seeds, components = [], [], [], []
        for j in range(count):
            s = derive_sample_seed(seed, f'path5-candidate-{j}', sample_id)
            rng = torch.Generator(device=z.device).manual_seed(s)
            i = int(torch.multinomial(logits.softmax(1)[0], 1, generator=rng))
            eps = torch.randn(z.shape, generator=rng, device=z.device, dtype=z.dtype)
            delta = means[:, i] + variance[:, i].sqrt() * noise_scale * eps
            outputs.append(z + delta * self.delta_std + self.delta_mean)
            if score_candidates:
                scores.append(self.rank(z, text, delta))
            seeds.append(s)
            components.append(i)
        return torch.cat(outputs), torch.cat(scores) if scores else z.new_empty(0), seeds, components

    @torch.no_grad()
    def select(self, z, text, *, sample_id, seed, count, noise_scale, policy):
        if policy not in ('first', 'ranker'):
            raise ValueError('policy must be first or ranker')
        candidates, scores, seeds, components = self.candidates(z, text, sample_id=sample_id, seed=seed, count=count, noise_scale=noise_scale, score_candidates=policy == 'ranker')
        chosen = 0 if policy == 'first' else int(scores.argmin())
        return candidates[chosen:chosen+1], {'seeds': seeds, 'components': components, 'selected': chosen, 'predicted_errors': scores.cpu().tolist()}


def make_model(config, seed):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        return Path5Mixture(config)
