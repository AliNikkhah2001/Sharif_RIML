"""CPU synthetic software checks; results are not research findings."""
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from production_mappers import MapperConfig, create_mapper
from mapper_training import MapperTrainer, TrainingConfig, load_mapper

@pytest.fixture(scope="module", autouse=True)
def limit_cpu_threads():
    # Avoid oversubscribing tiny convolutions without affecting other tests.
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def synthetic(n=8):
    g = torch.Generator().manual_seed(65)
    z = torch.randn(n, 2, 4, 4, generator=g)
    text = torch.randn(n, 3, generator=g)
    target = z + 0.15 * z + 0.1 * text[:, :2, None, None]
    return z, text, target


def config(kind):
    return MapperConfig(kind, channels=2, text_dim=3, width=8, latent_dim=3,
                        diffusion_steps=8, beta_kl=0.001, kl_warmup_steps=5)


@pytest.mark.parametrize("kind", ["m1", "m2", "m3"])
def test_contract_gradients_and_seeded_inference(kind):
    z, text, target = synthetic(3)
    model = create_mapper(config(kind), 12)
    loss, _ = model.loss(z, text, target, generator=torch.Generator().manual_seed(1))
    loss.backward()
    assert torch.isfinite(loss)
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    a = model.map(z, text, generator=torch.Generator().manual_seed(100), sample_steps=4)
    b = model.map(z, text, generator=torch.Generator().manual_seed(100), sample_steps=4)
    assert torch.equal(a, b) and a.shape == z.shape and torch.isfinite(a).all()
    with pytest.raises(ValueError):
        model.map(z, text[:, :2])
    if kind != "m1":
        with pytest.raises(ValueError, match="Generator"):
            model.map(z, text)
        rng_before = torch.get_rng_state().clone()
        with pytest.raises(ValueError, match="Generator"):
            model.loss(z, text, target, generator=None)
        assert torch.equal(rng_before, torch.get_rng_state())


def test_vae_prior_has_no_target_and_deterministic_mean():
    z, text, _ = synthetic(3)
    model = create_mapper(config("m2"))
    # Inference must not access the posterior or need target deltas.
    def fail(*args, **kwargs):
        raise AssertionError("posterior accessed during prior inference")
    model._posterior = fail
    a = model.map(z, text, prior_mean=True)
    b = model.map(z, text, prior_mean=True, generator=torch.Generator().manual_seed(7))
    assert torch.equal(a, b)
    assert not torch.equal(model.map(z, text, generator=torch.Generator().manual_seed(1)),
                           model.map(z, text, generator=torch.Generator().manual_seed(2)))


def test_diffusion_schedule_and_ddim_equations():
    z, text, _ = synthetic(2)
    model = create_mapper(config("m3"))
    ab = model.alpha_bar
    assert torch.all((ab > 0) & (ab < 1)) and torch.all(ab[1:] < ab[:-1])
    assert ab[-1] < 0.001
    # An oracle producing a fixed epsilon must reproduce the analytic x0,
    # independent of the number of deterministic DDIM transitions.
    eps = torch.randn(z.shape, generator=torch.Generator().manual_seed(2))
    x0 = torch.randn(z.shape, generator=torch.Generator().manual_seed(3))
    x_terminal = ab[-1].sqrt() * x0 + (1 - ab[-1]).sqrt() * eps
    model.predict_epsilon = lambda noisy, z, text, t: eps
    for steps in (1, 2, 4, 8):
        out = model.map(z, text, sample_steps=steps, initial_noise=x_terminal)
        assert torch.allclose(out - z, x0, atol=2e-5, rtol=2e-5)
    for steps in (0, 9):
        with pytest.raises(ValueError):
            model.map(z, text, sample_steps=steps, initial_noise=x_terminal)


@pytest.mark.parametrize("kind", ["m1", "m2", "m3"])
def test_checkpoint_exact_resume_and_inference(kind, tmp_path):
    data = synthetic(7)
    trainer = MapperTrainer(config(kind), TrainingConfig(batch_size=3, seed=37), data,
                            revision="test", provenance={"dataset": "synthetic"})
    trainer.train_step()
    path = tmp_path / "mapper.pt"
    trainer.save(path)
    resumed = MapperTrainer.load(path, data)
    restored = load_mapper(path)
    z, text, _ = data
    def infer(model):
        return model.map(z, text, generator=torch.Generator().manual_seed(100))
    assert torch.equal(infer(trainer.model), infer(restored))
    for _ in range(5):
        assert trainer.train_step() == resumed.train_step()
    assert trainer.epoch == resumed.epoch and trainer.step == resumed.step
    for key, tensor in trainer.model.state_dict().items():
        assert torch.equal(tensor, resumed.model.state_dict()[key])
    altered = (data[0] + 1, *data[1:])
    with pytest.raises(ValueError, match="data differ"):
        MapperTrainer.load(path, altered)


@pytest.mark.parametrize("kind", ["m1", "m2", "m3"])
def test_tiny_fixed_synthetic_objective_can_decrease(kind):
    data = synthetic(8)
    model = create_mapper(config(kind), 1)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.003)
    # Reset randomness per step to make this a controlled overfitting check,
    # not a performance or generalization claim.
    def objective():
        return model.loss(*data[:2], data[2], generator=torch.Generator().manual_seed(4), step=100)[0]
    initial = float(objective().detach())
    for _ in range(60):
        optimizer.zero_grad(set_to_none=True)
        loss = objective()
        loss.backward()
        optimizer.step()
    assert float(objective().detach()) < initial * 0.5


@pytest.mark.parametrize("kwargs", [
    {"channels": True}, {"channels": 1.5}, {"text_dim": 0}, {"width": False},
    {"latent_dim": -1}, {"diffusion_steps": 1}, {"diffusion_steps": 2.5},
    {"kl_warmup_steps": -1}, {"kl_warmup_steps": True},
    {"beta_kl": float("nan")}, {"beta_kl": float("inf")}, {"beta_kl": True},
])
def test_mapper_config_rejects_invalid_parameters(kwargs):
    params = {"kind": "m1", "channels": 2, "text_dim": 3}
    params.update(kwargs)
    with pytest.raises(ValueError):
        MapperConfig(**params)


@pytest.mark.parametrize("kwargs", [
    {"batch_size": True}, {"batch_size": 1.5}, {"batch_size": 0},
    {"learning_rate": float("nan")}, {"learning_rate": float("inf")},
    {"learning_rate": True}, {"learning_rate": 0},
    {"weight_decay": float("nan")}, {"weight_decay": float("inf")},
    {"weight_decay": -1}, {"seed": True}, {"seed": -1}, {"seed": 2**63 - 2},
])
def test_training_config_rejects_invalid_parameters(kwargs):
    with pytest.raises(ValueError):
        TrainingConfig(**kwargs)


def test_training_only_normalization_and_validation_mse():
    data = synthetic()
    trainer = MapperTrainer(config("m1"), TrainingConfig(), data)
    delta = (data[2] - data[0]).double()
    assert trainer.model.delta_mean.item() == pytest.approx(delta.mean().item())
    assert trainer.model.delta_std.item() == pytest.approx(delta.std(unbiased=False).item())
    before = (trainer.model.delta_mean.clone(), trainer.model.delta_std.clone())
    assert trainer.evaluate_mse(synthetic(3)) >= 0
    assert torch.equal(before[0], trainer.model.delta_mean) and torch.equal(before[1], trainer.model.delta_std)
