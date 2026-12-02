"""ReNO trajectory machinery for local integration tests, not a validated teacher.

Uses the objective and update ordering of ReNO bd6f6ac, with paper reward
weights. Callers must supply the exact upstream generator, preprocessing and
scorers. No model loading, network access, or GPU launch happens here. Real
checkpoint revisions, preprocessing, and FP16 equivalence remain unverified.
"""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
import math

import torch
torch.use_deterministic_algorithms(True, warn_only=True)

try:  # Support both `import src.reno_teacher` and PYTHONPATH=src.
    from .sequential_reward_grad import sequential_image_gradient
except ImportError:
    from sequential_reward_grad import sequential_image_gradient

RENO_COMMIT = "bd6f6acfe369ee9c90e2c97c536113bdc1b6dcdb"
SD_TURBO_REVISION = "b261bac6fd2cf515557d5d0707481eafa0485ec2"
# Order matches get_reward_losses in the pinned upstream source.
REWARD_WEIGHTS = (("HPS", 5.0), ("ImageReward", 1.0),
                  ("CLIP", 1.0), ("PickScore", 0.05))


@dataclass
class TeacherResult:
    initial_latent: torch.Tensor
    best_latent: torch.Tensor
    final_latent: torch.Tensor
    initial_image: torch.Tensor
    best_image: torch.Tensor
    best_index: int
    trace: list[dict]
    updates: int


def _scalar(value: torch.Tensor, label: str) -> torch.Tensor:
    if not isinstance(value, torch.Tensor) or value.numel() != 1:
        raise ValueError(f"{label} must be a scalar tensor")
    if not torch.isfinite(value).all():
        raise ValueError(f"{label} must be finite")
    return value


def regularizer(latent: torch.Tensor) -> torch.Tensor:
    """Pinned trainer formula and cast order (norm first, then float32)."""
    norm = torch.linalg.vector_norm(latent).to(torch.float32)
    if not torch.isfinite(norm) or norm.item() <= 0:
        raise ValueError("latent norm must be positive and finite")
    dim = math.prod(latent.shape[1:])
    return 0.01 * (0.5 * norm**2 - (dim - 1) * torch.log(norm))


def _validate_latent(z: torch.Tensor) -> None:
    if not isinstance(z, torch.Tensor) or not z.is_floating_point():
        raise TypeError("latent must be a floating-point tensor")
    if z.ndim < 2 or z.shape[0] != 1 or z.numel() == 0:
        raise ValueError("latent must have a nonempty batch of exactly one")
    if not torch.isfinite(z).all():
        raise ValueError("latent must be finite")


def _validate_rewards(rewards: Mapping[str, Callable]) -> None:
    if set(rewards) != {name for name, _ in REWARD_WEIGHTS}:
        raise ValueError("exactly HPS, ImageReward, CLIP and PickScore are required")
    if not all(callable(rewards[name]) for name, _ in REWARD_WEIGHTS):
        raise TypeError("all reward losses must be callable")


def diagnostic_gradient(initial_latent: torch.Tensor, prompt: str, generate: Callable,
                        preprocess: Callable, rewards: Mapping[str, Callable], *,
                        mode: str) -> dict:
    """One un-clipped gradient, for separate-process joint/sequential diagnostics.

    Compare saved initial latent, generated image and component losses as well
    as gradients. Agreement on manufactured tensors is not real equivalence.
    """
    _validate_latent(initial_latent)
    _validate_rewards(rewards)
    if mode not in {"joint", "sequential"} or not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("valid mode and nonempty prompt required")
    z = initial_latent.detach().clone().requires_grad_(True)
    image = generate(z, prompt)
    if not isinstance(image, torch.Tensor) or image.shape[0] != 1 or not torch.isfinite(image).all():
        raise ValueError("image must be a finite batch of one")
    processed = preprocess(image)
    if not isinstance(processed, torch.Tensor) or not torch.isfinite(processed).all():
        raise ValueError("preprocessed image must be finite")
    penalty = _scalar(regularizer(z), "regularizer")
    if mode == "joint":
        losses = [_scalar(rewards[name](processed, prompt), name) for name, _ in REWARD_WEIGHTS]
        total = sum(loss * weight for loss, (_, weight) in zip(losses, REWARD_WEIGHTS))
        _scalar(total, "weighted reward loss")
        (total + penalty.to(total.dtype)).backward()
    else:
        funcs = [lambda x, name=name: _scalar(rewards[name](x, prompt), name)
                 for name, _ in REWARD_WEIGHTS]
        gradient, losses = sequential_image_gradient(processed, funcs, [w for _, w in REWARD_WEIGHTS])
        total = sum(loss * weight for loss, (_, weight) in zip(losses, REWARD_WEIGHTS))
        _scalar(total, "weighted reward loss")
        processed.backward(gradient)
        penalty.to(total.dtype).backward()
    if z.grad is None or not torch.isfinite(z.grad).all() or z.grad.norm().item() == 0:
        raise ValueError("latent gradient must be finite and nonzero")
    return {"initial_latent": initial_latent.detach().cpu().clone(),
            "image": image.detach().cpu().clone(),
            "gradient": z.grad.detach().cpu().clone(),
            "losses": {name: loss.item() for (name, _), loss in zip(REWARD_WEIGHTS, losses)},
            "loss_dtypes": {name: str(loss.dtype) for (name, _), loss in zip(REWARD_WEIGHTS, losses)},
            "regularizer_dtype": str(penalty.dtype),
            "weighted_losses": {name: (loss * weight).item()
                                for (name, weight), loss in zip(REWARD_WEIGHTS, losses)},
            "weighted_reward_loss": total.item(),
            "regularizer": penalty.item(),
            "objective": (total + penalty.to(total.dtype)).item()}


def run_trajectory(initial_latent: torch.Tensor, prompt: str, generate: Callable,
                   preprocess: Callable, rewards: Mapping[str, Callable], *,
                   mode: str = "joint", on_point: Callable | None = None,
                   n_points: int = 50) -> TeacherResult:
    """Evaluate ``n_points`` points and perform ``n_points - 1`` SGD updates; best uses reward only.

    Default ``n_points=50`` matches upstream ReNO (49 updates). Smaller values are
    for short test-time optimization ablations only; they are not claimed equivalent
    to the full teacher.

    ``generate(z, prompt)`` must reproduce upstream's seeded generator per call;
    each ``rewards[name](preprocessed_image, prompt)`` returns upstream's loss.
    ``on_point``, if supplied, receives detached CPU snapshots after each scored
    point and its associated update. They are evidence, not resumable optimizer
    checkpoints. Callback failures abort the run and propagate to the caller.
    This generic injection interface does not establish real ReNO equivalence.
    Sequential mode is experimental and requires a real joint-gradient check.
    """
    _validate_latent(initial_latent)
    _validate_rewards(rewards)
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("prompt must be a nonempty string")
    if not callable(generate) or not callable(preprocess):
        raise TypeError("generate and preprocess must be callable")
    if mode not in {"joint", "sequential"}:
        raise ValueError("mode must be joint or sequential")
    if on_point is not None and not callable(on_point):
        raise TypeError("on_point must be callable")
    if type(n_points) is not int or n_points < 2:
        raise ValueError("n_points must be an integer >= 2")

    last = n_points - 1
    z = torch.nn.Parameter(initial_latent.detach().clone())
    optimizer = torch.optim.SGD([z], lr=5, momentum=0.9, nesterov=True)
    initial = z.detach().cpu().clone()
    best_loss = float("inf")
    best_z = best_image = initial_image = None
    best_index = -1
    trace = []
    updates = 0
    for iteration in range(n_points):
        optimizer.zero_grad()
        image = generate(z, prompt)
        if not isinstance(image, torch.Tensor) or not image.is_floating_point():
            raise TypeError("generated image must be a floating-point tensor")
        if image.ndim < 2 or image.shape[0] != 1 or not torch.isfinite(image).all():
            raise ValueError("generated image must be finite and batch size one")
        if iteration == 0:
            initial_image = image.detach().cpu().clone()
        processed = preprocess(image)
        if not isinstance(processed, torch.Tensor) or not torch.isfinite(processed).all():
            raise ValueError("preprocessed image must be a finite tensor")
        if mode == "joint" or iteration == last:
            # The final point is scored only; upstream does no final backward.
            losses = [_scalar(rewards[name](processed, prompt), name)
                      for name, _ in REWARD_WEIGHTS]
            total = sum(loss * weight for loss, (_, weight) in zip(losses, REWARD_WEIGHTS))
        else:
            funcs = [lambda x, name=name: _scalar(rewards[name](x, prompt), name)
                     for name, _ in REWARD_WEIGHTS]
            # Upstream preprocesses once before all reward functions. Accumulating
            # here preserves that shared preprocessing graph.
            image_grad, losses = sequential_image_gradient(
                processed, funcs, [weight for _, weight in REWARD_WEIGHTS])
            total = sum(loss * weight for loss, (_, weight) in zip(losses, REWARD_WEIGHTS))
        _scalar(total, "weighted reward loss")
        penalty = _scalar(regularizer(z), "regularizer")
        score = total.item()
        if score < best_loss:  # strict inequality keeps first tied point
            best_loss = score
            best_index = iteration
            best_z = z.detach().cpu().clone()
            best_image = image.detach().cpu().clone()
        row = {"index": iteration, "losses": {name: loss.item() for (name, _), loss in zip(REWARD_WEIGHTS, losses)},
               "weighted_reward_loss": score, "regularizer": penalty.item(),
               "gradient_norm_before_clip": None}
        if iteration != last:
            if mode == "joint":
                (total + penalty.to(total.dtype)).backward()
            else:
                processed.backward(image_grad)
                penalty.to(total.dtype).backward()
            if z.grad is None or not torch.isfinite(z.grad).all():
                raise ValueError("latent gradient must be finite")
            grad_norm = torch.nn.utils.clip_grad_norm_(z, 0.1, error_if_nonfinite=True)
            if grad_norm.item() == 0:
                raise ValueError("latent gradient must be nonzero")
            row["gradient_norm_before_clip"] = grad_norm.item()
            optimizer.step()
            if not torch.isfinite(z).all():
                raise ValueError("updated latent must be finite")
            updates += 1
        trace.append(row)
        if on_point is not None:
            # The scored latent is the current best snapshot only when selected;
            # current_latent is explicitly the state after the associated update.
            on_point({"row": {**row, "losses": dict(row["losses"])},
                      "updates": updates, "best_index": best_index,
                      "current_latent_after_update": z.detach().cpu().clone(),
                      "best_latent": best_z.clone(), "best_image": best_image.clone(),
                      "initial_latent": initial.clone(), "initial_image": initial_image.clone()})
    return TeacherResult(initial, best_z, z.detach().cpu().clone(), initial_image,
                         best_image, best_index, trace, updates)
