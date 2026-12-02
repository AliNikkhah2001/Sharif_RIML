"""Optional M1 radius penalty and train-only selection; no training side effects.

Integration (not yet wired into MapperTrainer): for M1 only, obtain
``prediction = model.net(z, text)`` once, then pass it with z, target,
model.delta_mean, model.delta_std and a predeclared lambda to
``m1_geometry_loss``. Backpropagate its first return value in place of
``model.loss``; leave the M2/M3 paths untouched. Do not use ``model.map``:
that inference method disables gradients. At lambda=0 the exact existing
``F.mse_loss(prediction, (target-z-mean)/std)`` expression is returned.

The normalizer must be fitted solely to the training targets, as in
MapperTrainer. The normalized loss is [original-coordinate correction MSE +
lambda * mean_i((||z_i + delta_hat_i|| - ||target_i||)^2 / d)] / std^2.
It retains the existing normalized baseline computation, not a reconstructed
one; the penalty is computed per example, in the original latent scale.
No radius projection or quantile is applied. Log the raw original-unit radial
term and its normalized contribution, and examine train-only loss scales before
launching a sweep. Float32 (or float64) is required; AMP half predictions
must be explicitly promoted by the caller. This API cannot validate data
provenance, semantic leakage or the externally enforced test seal.

Suggested predeclared matrix: lambda = 0, 0.1, 1, same initial weights,
training data, order/seed, budget, optimizer, dtype and steps. Evaluate
training-set original-unit MSE at each predeclared checkpoint; choose the
minimum for each lambda and then across lambdas, breaking checkpoint ties by
earlier checkpoint and cross-lambda ties by lambda order (0, .1, 1). ``select_train_candidate`` enforces
the latter tie rule on supplied scalar measurements; checkpoint and data
provenance remain the caller's responsibility. No validation/test results may
be used for this selection. Train-set selection is optimistic and may favor
the baseline; it does not establish generalization.

Before any real use independently review teacher provenance and grouped split,
confirm original latent conventions, enforce test custody, and satisfy existing
real-data release gates. Record data/source hashes and dirty state, lambda,
normalizer, initialization/shuffle seeds, checkpoint/selection rule, optimizer,
precision, deterministic flags, library and hardware versions and resources.
Profile one representative batch (time, host RAM, allocated/reserved and external
peak VRAM) before scaling. Current mapper sweep is synthetic-only and does not
implement this integration; tests here are software checks, not findings.
"""
from __future__ import annotations

import math
from numbers import Real

import torch
import torch.nn.functional as F


LAMBDA_SWEEP = (0.0, 0.1, 1.0)


def m1_geometry_loss(prediction, z, target, delta_mean, delta_std, *, weight=0.0):
    """Return (scalar objective, detached diagnostics) for normalized M1 outputs.

    Inputs are same-shaped [batch, ...] finite float32/float64 tensors on one
    device, with a nonempty batch and at least one latent element per example.
    Mean and positive std are scalar train-fitted normalization constants.
    No broadcasting of prediction/z/target is permitted.
    """
    if isinstance(weight, bool) or not isinstance(weight, Real) or not math.isfinite(weight) or weight < 0:
        raise ValueError("weight must be finite and nonnegative")
    if not all(isinstance(x, torch.Tensor) for x in (prediction, z, target)):
        raise TypeError("prediction, z and target must be tensors")
    if z.ndim < 2 or any(n == 0 for n in z.shape):
        raise ValueError("latents must have a nonempty batch and latent dimensions")
    if any(x.shape != z.shape or x.dtype != z.dtype or x.device != z.device for x in (prediction, target)):
        raise ValueError("prediction, z and target must share shape, dtype and device")
    if z.dtype not in (torch.float32, torch.float64):
        raise ValueError("inputs must be float32 or float64")
    if not all(bool(torch.isfinite(x).all()) for x in (prediction, z, target)):
        raise ValueError("inputs must be finite")
    mean = torch.as_tensor(delta_mean, dtype=z.dtype, device=z.device)
    std = torch.as_tensor(delta_std, dtype=z.dtype, device=z.device)
    if mean.ndim != 0 or std.ndim != 0 or not bool(torch.isfinite(mean)) or not bool(torch.isfinite(std)) or not bool(std > 0):
        raise ValueError("normalization must be finite scalars with positive std")
    if mean.requires_grad or std.requires_grad:
        raise ValueError("normalization must be fixed, not trainable")

    delta = (target - z - mean) / std
    reconstruction = F.mse_loss(prediction, delta)
    if weight == 0:
        # No extra operations in the autograd graph: baseline value and gradients
        # are bitwise identical to the production M1 training expression.
        return reconstruction, {"reconstruction": reconstruction.detach()}

    # Accumulate at least float32, preserve float64 inputs and avoid square-root
    # derivative singularities at zero by using linalg.vector_norm directly.
    predicted_latent = z + prediction * std + mean
    pred_norm = torch.linalg.vector_norm(predicted_latent.reshape(z.shape[0], -1), dim=1)
    target_norm = torch.linalg.vector_norm(target.reshape(z.shape[0], -1), dim=1)
    d = z[0].numel()
    radial = ((pred_norm - target_norm).square() / d).mean()
    normalized_radial = radial / std.square()
    objective = reconstruction + weight * normalized_radial
    if not bool(torch.isfinite(objective)):
        raise FloatingPointError("nonfinite geometry objective")
    return objective, {"reconstruction": reconstruction.detach(),
                       "radial_original": radial.detach(),
                       "radial_normalized": normalized_radial.detach()}


def select_train_candidate(scores, *, split):
    """Select lambda by finite training MSE; exact ties favor LAMBDA_SWEEP order.

    ``scores`` must map each sweep float to the MSE of its selected checkpoint,
    all evaluated on the same fixed training examples. This is a boundary check,
    not proof of split provenance. Preselect each checkpoint by minimum train
    MSE with first epoch winning ties; never pass validation or test metrics.
    """
    if split != "train":
        raise ValueError("selection accepts training metrics only")
    if not isinstance(scores, dict) or len(scores) != len(LAMBDA_SWEEP) or set(scores) != set(LAMBDA_SWEEP):
        raise ValueError("scores must contain exactly the three sweep weights")
    for value in scores.values():
        if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value) or value < 0:
            raise ValueError("training MSE must be finite and nonnegative")
    return min(LAMBDA_SWEEP, key=lambda weight: scores[weight])
