"""Objective-preserving sequential reward-gradient primitive.

This is a generic PyTorch building block, not a ReNO integration. The caller
must ensure each callable reproduces the intended reward preprocessing, sign,
weight, reduction, and deterministic behavior. It does not load/offload models.
"""

from collections.abc import Callable, Sequence
import math
from numbers import Real

import torch


RewardLoss = Callable[[torch.Tensor], torch.Tensor]


def sequential_image_gradient(
    image: torch.Tensor,
    reward_losses: Sequence[RewardLoss],
    weights: Sequence[float],
    *,
    accumulation_dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
    """Accumulate per-scorer image gradients for a weighted scalar loss.

    ``image`` may retain a generator graph, which this function does not touch.
    Each scorer receives a fresh detached leaf with the same image values. The
    caller can propagate the result with ``image.backward(image_gradient)`` and
    separately add any latent-only regularizer before gradient clipping/updates.
    Scorers must not mutate the input, change model state, or use inconsistent
    randomness; only first-order gradients are supported. All scorer parameters
    must be frozen by the caller: ordinary backward is needed for reentrant
    checkpoints and otherwise accumulates parameter gradients. This generic
    callable interface cannot verify parameter freezing. Offloading model weights,
    checking VRAM, and managing the generator graph are caller duties.
    """
    if not image.is_floating_point():
        raise TypeError("image must be a floating-point tensor")
    if len(reward_losses) == 0 or len(reward_losses) != len(weights):
        raise ValueError("provide equally sized nonempty reward losses and weights")
    if not torch.empty((), dtype=accumulation_dtype).is_floating_point():
        raise TypeError("accumulation_dtype must be floating point")
    if any(isinstance(w, bool) or not isinstance(w, Real) or not math.isfinite(w) for w in weights):
        raise ValueError("reward weights must be finite real numbers")

    total = torch.zeros_like(image, dtype=accumulation_dtype)
    components = []
    for reward_loss, weight in zip(reward_losses, weights):
        leaf = image.detach().clone().requires_grad_(True)
        loss = reward_loss(leaf)
        if not isinstance(loss, torch.Tensor) or loss.numel() != 1:
            raise ValueError("each reward loss must return one scalar tensor")
        if not torch.isfinite(loss).all():
            raise ValueError("reward loss must be finite")
        (loss * weight).backward()
        gradient = leaf.grad
        if gradient is None or not torch.isfinite(gradient).all():
            raise ValueError("reward gradient must be present and finite")
        total.add_(gradient.detach().to(dtype=accumulation_dtype))
        components.append(loss.detach())
    return total.to(dtype=image.dtype), tuple(components)
