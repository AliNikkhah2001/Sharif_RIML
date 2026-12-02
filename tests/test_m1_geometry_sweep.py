"""Synthetic-only checks of independent geometry sweep and checkpointing."""
import copy
import json
import subprocess
import sys

import pytest
import torch
from safetensors.torch import save_file

from src import m1_geometry_sweep as geo
from src.mapper_training import MapperTrainer, TrainingConfig
from src.production_mappers import MapperConfig


@pytest.fixture(autouse=True)
def single_thread():
    threads = torch.get_num_threads()
    deterministic = torch.are_deterministic_algorithms_enabled()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(deterministic)


@pytest.fixture
def data():
    g = torch.Generator().manual_seed(7)
    def split(n):
        z = torch.randn(n, 1, 4, 4, generator=g)
        return z, torch.randn(n, 2, generator=g), z + .3 * torch.randn(n, 1, 4, 4, generator=g)
    return {'train': split(3), 'validation': split(2)}


@pytest.fixture
def matrix():
    common = {'model': {'kind': 'm1', 'channels': 1, 'text_dim': 2, 'width': 4},
              'training': {'batch_size': 2, 'seed': 4}, 'epochs': 2, 'eval_seed': 11,
              'wall_seconds_cap': 60}
    return {'schema': 'm1-geometry-sweep-v1', 'trials': [{**copy.deepcopy(common), 'weight': w} for w in (0., .1, 1.)]}


PROV = {'kind': 'synthetic_fixture_not_research'}


def test_zero_weight_trainer_exact_parity(data):
    model = MapperConfig(kind='m1', channels=1, text_dim=2, width=4)
    training = TrainingConfig(batch_size=2, seed=5)
    a = MapperTrainer(model, training, data['train'])
    b = geo.GeometryTrainer(model, training, data['train'], weight=0)
    for _ in range(4):
        left, right = a.train_step(), b.train_step()
        assert left['loss'] == right['loss']
        assert all(torch.equal(x, y) for x, y in zip(a.model.parameters(), b.model.parameters()))
        assert torch.equal(a.shuffle_rng.get_state(), b.shuffle_rng.get_state())
        assert 'radial_original' in right


def test_weight_gradients_change_update(data):
    model = MapperConfig(kind='m1', channels=1, text_dim=2, width=4)
    training = TrainingConfig(batch_size=2, seed=5)
    a = geo.GeometryTrainer(model, training, data['train'], weight=0)
    b = geo.GeometryTrainer(model, training, data['train'], weight=1)
    a.train_step()
    b.train_step()
    assert any(not torch.equal(x.grad, y.grad) for x, y in zip(a.model.parameters(), b.model.parameters()))
    assert all(torch.isfinite(x.grad).all() for x in b.model.parameters())


def test_resume_mid_epoch_preserves_state_and_weight(data, tmp_path):
    model = MapperConfig(kind='m1', channels=1, text_dim=2, width=4)
    training = TrainingConfig(batch_size=2, seed=5)
    original = geo.GeometryTrainer(model, training, data['train'], weight=.1)
    original.train_step()
    original.save(tmp_path / 'step.pt')
    restored = geo.GeometryTrainer.load(tmp_path / 'step.pt', data['train'])
    assert restored.weight == .1 and restored.cursor == 2
    for _ in range(4):
        assert original.train_step() == restored.train_step()
        assert all(torch.equal(x, y) for x, y in zip(original.model.parameters(), restored.model.parameters()))
    base = MapperTrainer(model, training, data['train'])
    base.save(tmp_path / 'base.pt')
    with pytest.raises(ValueError, match='geometry metadata'):
        geo.GeometryTrainer.load(tmp_path / 'base.pt', data['train'])


def test_sweep_execution_selection_and_rejection(data, matrix, tmp_path):
    paths = []
    for i in range(3):
        path = tmp_path / str(i)
        result = geo.run_trial(matrix, i, data, PROV, path)
        assert result['status'] == 'complete' and len(result['epochs']) == 2
        assert result['label'] == 'synthetic_fixture_not_research'
        assert result['epochs'][0]['train']['radial_original'] >= 0
        restored = geo.GeometryTrainer.load(path / 'last.pt', data['train'])
        assert restored.weight == matrix['trials'][i]['weight']
        assert restored.evaluate_mse(data['validation']) == pytest.approx(result['epochs'][-1]['validation_mse'])
        paths.append(path)
    selection = geo.select_trials(paths[::-1])
    assert selection['validation_mse'] == min(json.loads((p / 'metrics.json').read_text())['best_validation_mse'] for p in paths)
    altered = copy.deepcopy(matrix)
    altered['trials'][0]['weight'] = .5
    with pytest.raises(ValueError, match='resume configuration'):
        geo.run_trial(altered, 0, data, PROV, paths[0], resume=True)
    bad = copy.deepcopy(matrix)
    bad['trials'][0]['model']['kind'] = 'm2'
    with pytest.raises(ValueError, match='M1 only'):
        geo.run_trial(bad, 0, data, PROV, tmp_path / 'bad')
    with pytest.raises(ValueError, match='only train and validation'):
        geo.run_trial(matrix, 0, {**data, 'test': data['validation']}, PROV, tmp_path / 'bad2')


def test_timeout_resume_matches_uninterrupted(data, matrix, tmp_path, monkeypatch):
    orig = geo.GeometryTrainer.train_step
    clock = {'t': 0}
    monkeypatch.setattr(geo.time, 'monotonic', lambda: clock['t'])
    def delayed(self):
        result = orig(self)
        clock['t'] += 70
        return result
    monkeypatch.setattr(geo.GeometryTrainer, 'train_step', delayed)
    result = geo.run_trial(matrix, 1, data, PROV, tmp_path / 'resumed')
    assert result['status'] == 'time_cap_reached'
    checkpoint = geo.GeometryTrainer.load(tmp_path / 'resumed' / 'last.pt', data['train'])
    assert checkpoint.cursor == 2 and checkpoint.weight == .1
    monkeypatch.setattr(geo.GeometryTrainer, 'train_step', orig)
    resumed = geo.run_trial(matrix, 1, data, PROV, tmp_path / 'resumed', resume=True)
    straight = geo.run_trial(matrix, 1, data, PROV, tmp_path / 'straight')
    assert resumed['epochs'] == straight['epochs']
    a = geo.GeometryTrainer.load(tmp_path / 'resumed' / 'last.pt', data['train'])
    b = geo.GeometryTrainer.load(tmp_path / 'straight' / 'last.pt', data['train'])
    assert all(torch.equal(x, y) for x, y in zip(a.model.parameters(), b.model.parameters()))


def test_cli_fixture(data, matrix, tmp_path):
    fixture = tmp_path / 'fixture'
    fixture.mkdir()
    manifest = {'schema': 'mapper-synthetic-fixture-v1', 'prompts': [
        {'id': 'p1', 'text': 'red tree', 'split': 'train', 'group_id': 'a', 'noise_seeds': ['1', '2', '3']},
        {'id': 'p2', 'text': 'blue car', 'split': 'validation', 'group_id': 'b', 'noise_seeds': ['4', '5']}], 'files': {}}
    for split, (z, text, target) in data.items():
        path = fixture / f'{split}.safetensors'
        save_file({'initial_latent': z, 'prompt_embedding': text, 'optimized_latent': target}, str(path))
        manifest['files'][split] = geo.adapters.digest(path)
    (fixture / 'manifest.json').write_text(json.dumps(manifest))
    config = tmp_path / 'matrix.json'
    config.write_text(json.dumps(matrix))
    proc = subprocess.run([sys.executable, '-m', 'src.m1_geometry_sweep', 'run', '--mode', 'synthetic-fixture',
                           '--data', str(fixture), '--config', str(config), '--trial', '0', '--output', str(tmp_path / 'cli')],
                          capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    assert json.loads(proc.stdout)['label'] == 'synthetic_fixture_not_research'
