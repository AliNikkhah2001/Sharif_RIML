"""CPU synthetic software tests only; not research results."""
import copy
import json
import os
import random
import subprocess
import sys

import numpy as np
import pytest
import torch
from safetensors.torch import save_file

from src import path4_geometry as path4
from src.mapper_sweep import digest, load_fixture, write_json
from src.mapper_training import MapperTrainer
from src.production_mappers import create_mapper


@pytest.fixture(autouse=True)
def single_thread():
    threads, deterministic = torch.get_num_threads(), torch.are_deterministic_algorithms_enabled()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(deterministic)


@pytest.fixture
def fixture(tmp_path):
    root = tmp_path / 'fixture'
    root.mkdir()
    rows = [{'id': 'a', 'text': 'red car', 'split': 'train', 'group_id': 'a', 'noise_seeds': ['1', '2']},
            {'id': 'b', 'text': 'green tree', 'split': 'train', 'group_id': 'b', 'noise_seeds': ['3']},
            {'id': 'c', 'text': 'blue ball', 'split': 'validation', 'group_id': 'c', 'noise_seeds': ['4', '5']},
            {'id': 'd', 'text': 'yellow house', 'split': 'validation', 'group_id': 'd', 'noise_seeds': ['6']}]
    manifest = {'schema': 'mapper-synthetic-fixture-v1', 'prompts': rows, 'files': {}}
    for split, count in [('train', 3), ('validation', 3)]:
        rng = torch.Generator().manual_seed(91 if split == 'train' else 92)
        z = torch.randn((count, 2, 4, 4), generator=rng)
        text = torch.randn((count, 3), generator=rng)
        target = z + 0.1 * torch.randn(z.shape, generator=rng)
        path = root / (split + '.safetensors')
        save_file({'initial_latent': z, 'optimized_latent': target, 'prompt_embedding': text}, str(path))
        manifest['files'][split] = digest(path)
    write_json(root / 'manifest.json', manifest)
    return root


@pytest.fixture
def config():
    return {'schema': 'path4-v1', 'model': {'kind': 'm1', 'channels': 2, 'text_dim': 3, 'width': 4},
            'training': {'batch_size': 2, 'learning_rate': 0.001, 'seed': 42}, 'epochs': 2,
            'wall_seconds_cap': 60, 'radial_weight': 0.1, 'trust_quantile': 0.75,
            'scales': [0, 0.5, 1, 1.5], 'branch': 'combined'}


def test_projection_and_zero_gradients():
    delta = torch.tensor([[[[3., 4.]]], [[[0., 0.]]]], requires_grad=True)
    projected = path4.project(delta, 2)
    assert torch.allclose(projected.flatten(1).norm(dim=1), torch.tensor([2., 0.]))
    projected.square().sum().backward()
    assert torch.isfinite(delta.grad).all()
    assert torch.equal(path4.project(delta.detach(), 0), torch.zeros_like(delta))
    with pytest.raises(ValueError):
        path4.project(delta, float('nan'))


def test_baseline_loss_equals_existing_m1(fixture, config):
    data, _ = load_fixture(fixture)
    model_cfg, train_cfg = path4.validate_config(config)
    trainer = MapperTrainer(model_cfg, train_cfg, data['train'])
    z, text, target = data['train']
    baseline, mse, _ = path4.geometry_loss(trainer.model, z, text, target, 0., None)
    existing, _ = trainer.model.loss(z, text, target, generator=None)
    assert torch.allclose(baseline, existing, atol=1e-6)
    assert torch.equal(baseline, mse)


def test_paired_training_checkpoint_and_scale_sweep(fixture, config, tmp_path):
    data, provenance = load_fixture(fixture)
    for branch in ('baseline', 'radial', 'trust', 'combined'):
        cfg = dict(config, branch=branch)
        out = tmp_path / branch
        result = path4.run(cfg, data, provenance, ['c', 'c', 'd'], out)
        assert result['status'] == 'complete' and result['completed_epochs'] == 2
        metrics = json.loads((out / 'validation.json').read_text())
        assert metrics['label'] == 'synthetic_fixture_not_research'
        assert metrics['identity']['mse_record_mean'] == pytest.approx(metrics['scales']['0']['mse_record_mean'])
        assert metrics['teacher_oracle_reference']['mse_record_mean'] == 0
        assert metrics['identity']['correction_cosine_undefined'] == 3
        assert metrics['best_checkpoint_sha256'] == digest(out / 'best.pt')
        model, radius, meta = path4.load_checkpoint(out / 'best.pt')
        pred = path4.predict(model, data['validation'][0], data['validation'][1], 1.5, radius)
        assert torch.isfinite(pred).all()
        if branch in ('trust', 'combined'):
            assert (pred - data['validation'][0]).flatten(1).norm(dim=1).max() <= radius + 1e-5
        else:
            assert radius is None
        assert meta['config']['branch'] == branch
        assert meta['train_tensor_sha256'] and meta['source_sha256']['path4_geometry.py']
    one = path4.run(config, data, provenance, ['c', 'c', 'd'], tmp_path / 'again')
    assert one['status'] == 'complete'
    a = json.loads((tmp_path / 'combined' / 'validation.json').read_text())
    b = json.loads((tmp_path / 'again' / 'validation.json').read_text())
    assert a['scales'] == b['scales']
    assert a['scales']['1']['prompts'] == 2


def test_reported_inference_radii_use_train_only(fixture, config, tmp_path):
    data, provenance = load_fixture(fixture)
    cfg = dict(config, branch='radial', radial_weight=1., inference_quantiles=[0.5, 0.9], projection_training=False)
    path4.run(cfg, data, provenance, ['c', 'c', 'd'], tmp_path / 'reported')
    meta = json.loads((tmp_path / 'reported' / 'run.json').read_text())
    results = json.loads((tmp_path / 'reported' / 'validation.json').read_text())
    norms = (data['train'][2].double() - data['train'][0].double()).flatten(1).norm(dim=1)
    for q in (0.5, 0.9):
        assert results['inference_radius_sweep'][str(q)]['radius'] == pytest.approx(float(torch.quantile(norms, q)))
    assert meta['training_radius'] is None and meta['effective_radial_weight'] == 1.


def test_radius_train_only_and_mse_group_weight(fixture, config, tmp_path):
    data, provenance = load_fixture(fixture)
    path4.run(config, data, provenance, ['c', 'c', 'd'], tmp_path / 'first')
    changed = dict(data)
    z, text, target = data['validation']
    changed['validation'] = (z, text, target + 100)
    path4.run(config, changed, provenance, ['c', 'c', 'd'], tmp_path / 'second')
    first = json.loads((tmp_path / 'first' / 'run.json').read_text())
    second = json.loads((tmp_path / 'second' / 'run.json').read_text())
    assert first['train_only_radius'] == second['train_only_radius']
    assert first['normalization'] == second['normalization']
    d = path4.diagnostics(z, target, z, ['c', 'c', 'd'])
    assert d['mse_prompt_mean'] == pytest.approx(sum(d['prompt_mse'].values()) / 2)


def test_cli_and_reject_test_or_cross_group(fixture, config, tmp_path):
    conf = tmp_path / 'config.json'
    write_json(conf, config)
    cmd = [sys.executable, '-m', 'src.path4_geometry', '--mode', 'synthetic-fixture', '--data', str(fixture),
           '--config', str(conf), '--branch', 'trust', '--output', str(tmp_path / 'cli'), '--device', 'cpu']
    result = subprocess.run(cmd, capture_output=True, text=True, env={**os.environ, 'OMP_NUM_THREADS': '1'}, timeout=30)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)['label'] == 'synthetic_fixture_not_research'
    resumed = subprocess.run(cmd + ['--resume'], capture_output=True, text=True,
                             env={**os.environ, 'OMP_NUM_THREADS': '1'}, timeout=30)
    assert resumed.returncode == 0, resumed.stderr
    assert json.loads(resumed.stdout)['completed_epochs'] == 2
    manifest = json.loads((fixture / 'manifest.json').read_text())
    manifest['prompts'][-1]['group_id'] = 'a'
    write_json(fixture / 'manifest.json', manifest)
    with pytest.raises(ValueError, match='group leakage'):
        load_fixture(fixture)
    manifest['prompts'][-1]['split'] = 'test'
    write_json(fixture / 'manifest.json', manifest)
    with pytest.raises(ValueError, match='no test data'):
        load_fixture(fixture)


def assert_nested_equal(left, right):
    if isinstance(left, torch.Tensor):
        assert torch.equal(left, right)
    elif isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left:
            assert_nested_equal(left[key], right[key])
    elif isinstance(left, (list, tuple)):
        assert len(left) == len(right)
        for a, b in zip(left, right):
            assert_nested_equal(a, b)
    else:
        assert left == right


@pytest.mark.parametrize('stop_after_step', [1, 2, 3])
def test_resume_matches_uninterrupted_at_batch_boundaries(fixture, config, tmp_path, monkeypatch, stop_after_step):
    data, provenance = load_fixture(fixture)
    ids = ['c', 'c', 'd']
    full, resumed = tmp_path / 'full', tmp_path / 'resumed'
    path4.run(config, data, provenance, ids, full)
    original_save = path4._atomic_torch_save
    interrupted = False

    def interrupt_after_checkpoint(payload, path):
        nonlocal interrupted
        original_save(payload, path)
        # The second batch is saved before epoch validation; the third is after
        # an epoch boundary and verifies preservation of the best-so-far model.
        if (path.name == 'last.pt' and payload['step'] == stop_after_step
                and payload['cursor'] > 0 and not interrupted):
            interrupted = True
            raise KeyboardInterrupt('simulated process interruption')

    with monkeypatch.context() as patch:
        patch.setattr(path4, '_atomic_torch_save', interrupt_after_checkpoint)
        with pytest.raises(KeyboardInterrupt):
            path4.run(config, data, provenance, ids, resumed)
    saved = torch.load(resumed / 'last.pt', map_location='cpu', weights_only=True)
    progress = json.loads((resumed / 'metrics.json').read_text())
    assert interrupted and saved['step'] == progress['step'] == stop_after_step
    assert progress['cursor'] == saved['cursor'] > 0
    if stop_after_step == 3:
        assert saved['best_payload'] is not None and saved['epoch'] == 1
    result = path4.run(config, data, provenance, ids, resumed, resume=True)
    assert result['status'] == 'complete' and result['step'] == 4
    expected = torch.load(full / 'last.pt', map_location='cpu', weights_only=True)
    actual = torch.load(resumed / 'last.pt', map_location='cpu', weights_only=True)
    for key in ('model', 'optimizer', 'shuffle_rng', 'epoch', 'step', 'cursor', 'permutation', 'losses', 'best'):
        assert_nested_equal(expected[key], actual[key])
    for a, b in zip(expected['history'], actual['history']):
        assert {k: v for k, v in a.items() if k != 'elapsed_seconds'} == {k: v for k, v in b.items() if k != 'elapsed_seconds'}
    assert_nested_equal(expected['best_payload']['model'], actual['best_payload']['model'])
    assert expected['best_payload']['epoch'] == actual['best_payload']['epoch']
    for name in ('full', 'resumed'):
        metrics = json.loads((tmp_path / name / 'validation.json').read_text())
        metrics.pop('best_checkpoint_sha256')
        if name == 'full':
            expected_metrics = metrics
        else:
            assert metrics == expected_metrics


@pytest.mark.parametrize('change', ['config', 'train', 'validation', 'prompt_ids', 'provenance', 'config_hash', 'source', 'hardware'])
def test_resume_rejects_identity_mismatches(fixture, config, tmp_path, monkeypatch, change):
    data, provenance = load_fixture(fixture)
    ids = ['c', 'c', 'd']
    out = tmp_path / 'run'
    path4.run(config, data, provenance, ids, out, config_sha256='original')
    old = digest(out / 'last.pt')
    sha = 'original'
    if change == 'config':
        config = dict(config, radial_weight=0.3)
    elif change in ('train', 'validation'):
        data = dict(data)
        z, text, target = data[change]
        data[change] = (z, text, target + 0.01)
    elif change == 'prompt_ids':
        ids = ['c', 'd', 'd']
    elif change == 'provenance':
        provenance = dict(provenance, manifest_sha256='different')
    elif change == 'config_hash':
        sha = 'different'
    elif change == 'source':
        original_digest = path4.digest
        monkeypatch.setattr(path4, 'digest', lambda p: 'different' if str(p).endswith('production_mappers.py') else original_digest(p))
    elif change == 'hardware':
        monkeypatch.setattr(path4.platform, 'python_version', lambda: 'different')
    with pytest.raises(ValueError, match='resume mismatch'):
        path4.run(config, data, provenance, ids, out, config_sha256=sha, resume=True)
    assert digest(out / 'last.pt') == old


def test_wall_cap_resumes_without_losing_progress(fixture, config, tmp_path, monkeypatch):
    data, provenance = load_fixture(fixture)
    out = tmp_path / 'cap'
    # Simulate a cap at the first batch boundary without changing the config.
    with monkeypatch.context() as patch:
        moments = iter([0., 0., 0., 61., 61., 61.])
        patch.setattr(path4.time, 'monotonic', lambda: next(moments, 61.))
        stopped = path4.run(config, data, provenance, ['c', 'c', 'd'], out)
    assert stopped['status'] == 'time_cap_reached'
    assert (out / 'last.pt').exists()
    result = path4.run(config, data, provenance, ['c', 'c', 'd'], out, resume=True)
    assert result['status'] == 'complete' and result['step'] == 4


def test_resume_restores_global_rng_streams(fixture, config, tmp_path, monkeypatch):
    data, provenance = load_fixture(fixture)
    out = tmp_path / 'rng'
    path4.run(config, data, provenance, ['c', 'c', 'd'], out)
    saved = torch.load(out / 'last.pt', map_location='cpu', weights_only=True)
    random.seed(123)
    np.random.seed(123)
    torch.manual_seed(123)
    path4.run(config, data, provenance, ['c', 'c', 'd'], out, resume=True)
    assert random.getstate() == saved['python_rng']
    np_state = np.random.get_state()
    assert np_state[0] == saved['numpy_rng']['name']
    assert np_state[1].tolist() == saved['numpy_rng']['keys']
    assert np_state[2:] == (saved['numpy_rng']['position'], saved['numpy_rng']['has_gauss'],
                            saved['numpy_rng']['cached_gaussian'])
    assert torch.equal(torch.get_rng_state(), saved['torch_cpu_rng'])


def test_atomic_checkpoint_retains_previous_on_save_failure(tmp_path, monkeypatch):
    path = tmp_path / 'last.pt'
    path4._atomic_torch_save({'step': 1}, path)
    before = path.read_bytes()

    def fail_save(payload, stream):
        stream.write(b'incomplete')
        raise OSError('simulated write failure')

    monkeypatch.setattr(path4.torch, 'save', fail_save)
    with pytest.raises(OSError, match='simulated'):
        path4._atomic_torch_save({'step': 2}, path)
    assert path.read_bytes() == before
    assert list(tmp_path.iterdir()) == [path]


def test_invalid_config_and_undefined_correlations(config):
    cfg = copy.deepcopy(config)
    cfg['scales'] = [1, float('nan')]
    with pytest.raises(ValueError):
        path4.validate_config(cfg)
    cfg = copy.deepcopy(config)
    cfg['trust_quantile'] = -1
    with pytest.raises(ValueError):
        path4.validate_config(cfg)
    z = torch.zeros(2, 1, 2, 2)
    d = path4.diagnostics(z, z, z, ['a', 'b'])
    assert d['input_target_norm_pearson'] is None
    assert d['correction_cosine_mean'] is None
