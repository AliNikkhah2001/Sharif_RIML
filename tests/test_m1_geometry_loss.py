"""Synthetic-only numerical and integration checks; no research claims."""
import copy

import pytest
import torch
import torch.nn.functional as F

from src.m1_geometry_loss import LAMBDA_SWEEP, m1_geometry_loss, select_train_candidate
from src.production_mappers import MapperConfig, create_mapper


def test_per_example_radial_formula_and_original_scale():
    # Different radii per example ensure batch norm is not used accidentally.
    z = torch.tensor([[3., 4.], [0., 0.]], dtype=torch.float64)
    target = torch.tensor([[0., 0.], [0., 6.]], dtype=torch.float64)
    prediction = torch.tensor([[1., -2.], [2., 1.]], dtype=torch.float64, requires_grad=True)
    mean, std = 0.5, 2.0
    loss, metrics = m1_geometry_loss(prediction, z, target, mean, std, weight=0.1)
    per_example = []
    for i in range(2):
        predicted = z[i] + std * prediction[i] + mean
        per_example.append((torch.linalg.vector_norm(predicted) - torch.linalg.vector_norm(target[i])) ** 2 / 2)
    radial = torch.stack(per_example).mean()
    baseline = F.mse_loss(prediction, (target - z - mean) / std)
    torch.testing.assert_close(metrics['radial_original'], radial)
    torch.testing.assert_close(metrics['radial_normalized'], radial / std ** 2)
    torch.testing.assert_close(loss, baseline + 0.1 * radial / std ** 2)
    assert not metrics['radial_original'].requires_grad
    loss.backward()
    assert torch.isfinite(prediction.grad).all()


@pytest.mark.parametrize('weight', [0.1, 1.0])
def test_zero_norm_has_finite_gradient(weight):
    z = torch.zeros(2, 1, 2, 2)
    pred = torch.zeros_like(z, requires_grad=True)
    target = torch.stack((torch.zeros(1, 2, 2), torch.ones(1, 2, 2)))
    loss, _ = m1_geometry_loss(pred, z, target, 0., 1., weight=weight)
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(pred.grad).all()


def test_gradcheck():
    torch.manual_seed(3)
    z = torch.randn(3, 2, 2, dtype=torch.float64)
    target = torch.randn_like(z)
    pred = torch.randn_like(z, requires_grad=True)
    assert torch.autograd.gradcheck(lambda x: m1_geometry_loss(x, z, target, 0.3, 1.4, weight=1.)[0], (pred,))


def test_zero_weight_exact_m1_loss_gradients_and_update():
    torch.manual_seed(4)
    model = create_mapper(MapperConfig(kind='m1', channels=1, text_dim=2, width=4), seed=8)
    model.set_normalization(.13, .27)
    reference = copy.deepcopy(model)
    z = torch.randn(2, 1, 4, 4)
    text = torch.randn(2, 2)
    target = torch.randn_like(z)
    ref_loss, _ = reference.loss(z, text, target, generator=None)
    loss, metrics = m1_geometry_loss(model.net(z, text), z, target, model.delta_mean, model.delta_std, weight=0)
    assert torch.equal(ref_loss, loss)
    assert torch.equal(metrics['reconstruction'], ref_loss)
    ref_loss.backward()
    loss.backward()
    for p, ref in zip(model.parameters(), reference.parameters()):
        assert torch.equal(p.grad, ref.grad)
    opt, ref_opt = torch.optim.AdamW(model.parameters()), torch.optim.AdamW(reference.parameters())
    opt.step()
    ref_opt.step()
    for p, ref in zip(model.parameters(), reference.parameters()):
        assert torch.equal(p, ref)


@pytest.mark.parametrize('weight', LAMBDA_SWEEP)
def test_deterministic_synthetic_m1_step(weight):
    torch.manual_seed(11)
    z = torch.randn(2, 1, 4, 4)
    text = torch.randn(2, 2)
    target = torch.randn_like(z)
    def step():
        model = create_mapper(MapperConfig(kind='m1', channels=1, text_dim=2, width=4), seed=9)
        model.set_normalization(.2, .4)
        optimizer = torch.optim.AdamW(model.parameters())
        loss, _ = m1_geometry_loss(model.net(z, text), z, target, model.delta_mean, model.delta_std, weight=weight)
        loss.backward()
        optimizer.step()
        return loss.detach(), [p.detach().clone() for p in model.parameters()]
    first, second = step(), step()
    assert torch.equal(first[0], second[0])
    assert all(torch.equal(a, b) for a, b in zip(first[1], second[1]))


def test_train_only_selection_and_ties():
    assert select_train_candidate({0.: .3, .1: .2, 1.: .2}, split='train') == .1
    assert select_train_candidate({0.: .2, .1: .2, 1.: .2}, split='train') == 0.
    for split in ('validation', 'test', ''):
        with pytest.raises(ValueError, match='training metrics only'):
            select_train_candidate({0.: 1., .1: 1., 1.: 1.}, split=split)
    for scores in ({0.: 1.}, {0.: 1., .1: float('nan'), 1.: 1.}, {0.: 1., .1: -1., 1.: 1.}):
        with pytest.raises(ValueError):
            select_train_candidate(scores, split='train')


@pytest.mark.parametrize('weight', [-1, float('inf'), float('nan'), True])
def test_invalid_weight(weight):
    x = torch.zeros(1, 2)
    with pytest.raises(ValueError, match='weight'):
        m1_geometry_loss(x, x, x, 0., 1., weight=weight)


def test_invalid_inputs_and_nonfinite():
    x = torch.zeros(1, 2)
    for prediction, z, target in [(x, x, torch.zeros(2)), (x.half(), x.half(), x.half()),
                                  (x, x, torch.full_like(x, float('nan'))),
                                  (torch.zeros(0, 2), torch.zeros(0, 2), torch.zeros(0, 2))]:
        with pytest.raises(ValueError):
            m1_geometry_loss(prediction, z, target, 0., 1.)
    for mean, std in [(0., 0.), (float('inf'), 1.), (torch.ones(2), 1.), (0., float('nan'))]:
        with pytest.raises(ValueError, match='normalization'):
            m1_geometry_loss(x, x, x, mean, std)
