"""CPU-only equivalence checks; not evidence that real ReNO fits on a GPU."""

import sys
from pathlib import Path

import pytest
import torch
from torch.utils.checkpoint import checkpoint

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from sequential_reward_grad import sequential_image_gradient


def generator(z):
    return torch.sin(z * 0.7) + 0.1 * z.square()


def scores():
    return (
        lambda x: x.square().mean(),
        lambda x: torch.sin(x).mean(),
        lambda x: (x - 0.3).abs().mean(),
        lambda x: (x * torch.roll(x, 1, -1)).mean(),
    )


def test_sequential_matches_joint_latent_gradient_and_regularizer():
    torch.manual_seed(11)
    original = torch.randn(2, 3, 5, 5, dtype=torch.float64)
    weights = (1.0, 5.0, 0.05, 1.0)
    z_joint = original.clone().requires_grad_(True)
    img_joint = generator(z_joint)
    joint = sum(w * f(img_joint) for f, w in zip(scores(), weights))
    regularizer = 0.01 * z_joint.square().sum()
    (joint + regularizer).backward()

    z_seq = original.clone().requires_grad_(True)
    img_seq = generator(z_seq)
    grad, components = sequential_image_gradient(
        img_seq, scores(), weights, accumulation_dtype=torch.float64
    )
    img_seq.backward(grad)
    (0.01 * z_seq.square().sum()).backward()
    torch.testing.assert_close(z_seq.grad, z_joint.grad, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(sum(w * c for c, w in zip(components, weights)), joint.detach())


def test_reentrant_checkpoint_matches_joint_with_frozen_scorers():
    model = torch.nn.Linear(4, 4, bias=False).double().requires_grad_(False)
    original = torch.randn(2, 4, dtype=torch.float64, generator=torch.Generator().manual_seed(43))

    def checkpointed(x):
        return checkpoint(model, x, use_reentrant=True).square().mean()

    z_joint = original.clone().requires_grad_(True)
    image_joint = generator(z_joint)
    (5 * checkpointed(image_joint) + image_joint.square().mean()).backward()
    z_seq = original.clone().requires_grad_(True)
    image_seq = generator(z_seq)
    grad, _ = sequential_image_gradient(image_seq, (checkpointed, lambda x: x.square().mean()),
                                        (5.0, 1.0), accumulation_dtype=torch.float64)
    image_seq.backward(grad)
    torch.testing.assert_close(z_seq.grad, z_joint.grad, rtol=1e-12, atol=1e-12)
    assert all(parameter.grad is None for parameter in model.parameters())


def test_rejects_invalid_inputs():
    image = torch.ones(1, 2, dtype=torch.float32)
    with pytest.raises(ValueError, match="equally sized"):
        sequential_image_gradient(image, (), ())
    with pytest.raises(ValueError, match="equally sized"):
        sequential_image_gradient(image, scores(), (1.0,))
    with pytest.raises(ValueError, match="one scalar"):
        sequential_image_gradient(image, (lambda x: x,), (1.0,))
    with pytest.raises(ValueError, match="finite"):
        sequential_image_gradient(image, (lambda x: x.sum() * float("nan"),), (1.0,))
    with pytest.raises(TypeError, match="floating-point"):
        sequential_image_gradient(torch.ones(1, dtype=torch.int64), scores(), (1, 1, 1, 1))
    with pytest.raises(ValueError, match="weights"):
        sequential_image_gradient(image, (lambda x: x.sum(),), (float("nan"),))
    with pytest.raises(ValueError, match="present"):
        sequential_image_gradient(image, (lambda x: torch.tensor(1.0, requires_grad=True),), (1.0,))
