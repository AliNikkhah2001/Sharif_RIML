"""CPU-only synthetic software checks; none are research findings."""
import copy
import json

import pytest
import torch
from safetensors.torch import save_file

from src import mapper_sweep
from src.path2_experiment import Path2Mapper, band_mse, bands, run_trial


@pytest.fixture(autouse=True)
def single_thread():
    threads = torch.get_num_threads()
    deterministic = torch.are_deterministic_algorithms_enabled()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(deterministic)


@pytest.fixture
def fixture(tmp_path):
    root = tmp_path / 'fixture'
    root.mkdir()
    manifest = {'schema': 'mapper-synthetic-fixture-v1', 'prompts': [
        {'id': 'a', 'text': 'red tree', 'split': 'train', 'group_id': 'a', 'noise_seeds': ['1', '2', '3']},
        {'id': 'b', 'text': 'blue car', 'split': 'validation', 'group_id': 'b', 'noise_seeds': ['4', '5']},
    ], 'files': {}}
    generator = torch.Generator().manual_seed(13)
    for split, n in [('train', 3), ('validation', 2)]:
        z = torch.randn(n, 1, 8, 8, generator=generator)
        text = torch.ones(n, 2)
        target = z + .1 * torch.randn(z.shape, generator=generator)
        path = root / (split + '.safetensors')
        save_file({'initial_latent': z, 'prompt_embedding': text, 'optimized_latent': target}, str(path))
        manifest['files'][split] = mapper_sweep.digest(path)
    mapper_sweep.write_json(root / 'manifest.json', manifest)
    return root


def spec(kind='multiscale'):
    return {'kind': kind, 'channels': 1, 'text_dim': 2, 'width': 4, 'cutoff': .125,
            'pool': 2, 'high_weight': 2., 'batch_size': 2, 'learning_rate': .001,
            'weight_decay': 0., 'seed': 42, 'epochs': 2, 'wall_seconds_cap': 60}


def test_matrix_includes_both_grid_scales():
    from pathlib import Path
    trials = json.loads(Path('configs/path2_sweep.json').read_text())['trials']
    for seed in (42, 43, 44):
        for kind in ('coarse', 'multiscale'):
            assert {t['pool'] for t in trials if t['seed'] == seed and t['kind'] == kind} == {2, 4}


def test_frequency_decomposition_and_gradients():
    x = torch.randn(2, 1, 8, 8, requires_grad=True)
    low, high = bands(x, .125)
    lm, hm = band_mse(x, .125)
    assert torch.allclose(low + high, x, atol=1e-6)
    assert torch.allclose(lm + hm, x.square().mean(), atol=1e-6)
    assert abs(float((low * high).mean().detach())) < 1e-6
    (lm + 2 * hm).backward()
    assert torch.isfinite(x.grad).all() and x.grad.abs().sum() > 0


@pytest.mark.parametrize('kind', ['single', 'coarse', 'multiscale'])
def test_full_trial_and_reproducibility(fixture, tmp_path, kind):
    data, provenance = mapper_sweep.load_fixture(fixture)
    first = run_trial(spec(kind), data, provenance, tmp_path / 'one')
    second = run_trial(spec(kind), data, provenance, tmp_path / 'two')
    assert first['status'] == 'complete'
    assert first['label'] == 'synthetic_fixture_not_research'
    assert [x['validation']['mse'] for x in first['epochs']] == [x['validation']['mse'] for x in second['epochs']]
    assert first['best_validation_mse'] == min(x['validation']['mse'] for x in first['epochs'])
    assert first['identity_validation']['mse'] == pytest.approx(first['identity_validation']['low_mse'] + first['identity_validation']['high_mse'], rel=1e-5)
    state = torch.load(tmp_path / 'one' / 'last.pt', weights_only=True)
    assert state['metadata']['spec']['seed'] == 42 and state['epoch'] == 2
    assert state['metadata']['parameter_count'] > 0 and state['best_model'] is not None
    best = torch.load(tmp_path / 'one' / 'best.pt', weights_only=True)
    assert best['spec']['seed'] == 42 and best['validation_mse'] == first['best_validation_mse']
    assert Path2Mapper(1, 2, 4, kind, .125, 2).load_state_dict(best['model'])
    with pytest.raises(FileExistsError):
        run_trial(spec(kind), data, provenance, tmp_path / 'one')


def test_resume_preserves_state_and_rejects_changes(fixture, tmp_path):
    data, prov = mapper_sweep.load_fixture(fixture)
    # Interrupted exactly after an epoch, constructed from the first checkpoint.
    run_trial(spec(), data, prov, tmp_path / 'full')
    state = torch.load(tmp_path / 'full' / 'last.pt', weights_only=True)
    # Force cooperative interruption before first training batch using a tiny cap.
    short = spec()
    short['wall_seconds_cap'] = 1e-12
    run_trial(short, data, prov, tmp_path / 'short')
    resumed = run_trial(short, data, prov, tmp_path / 'resume', resume=tmp_path / 'short' / 'last.pt')
    assert resumed['status'] == 'time_cap_reached'
    restored = torch.load(tmp_path / 'resume' / 'last.pt', weights_only=True)
    original = torch.load(tmp_path / 'short' / 'last.pt', weights_only=True)
    assert torch.equal(restored['shuffle_rng'], original['shuffle_rng'])
    assert restored['metadata']['spec']['seed'] == state['metadata']['spec']['seed']
    changed = copy.deepcopy(data)
    changed['train'][0][0, 0, 0, 0] += 1
    with pytest.raises(ValueError, match='data_hashes'):
        run_trial(short, changed, prov, tmp_path / 'changed', resume=tmp_path / 'short' / 'last.pt')


def test_interrupted_training_resumes_exactly(fixture, tmp_path, monkeypatch):
    from src import path2_experiment
    data, prov = mapper_sweep.load_fixture(fixture)
    full = run_trial(spec(), data, prov, tmp_path / 'uninterrupted')
    # Simulated clock yields exactly one epoch before the cooperative time cap.
    class Clock:
        def __init__(self):
            self.value = 0
        def __call__(self):
            self.value += 0.01
            return self.value
    candidate = spec()
    candidate['wall_seconds_cap'] = 0.025
    monkeypatch.setattr(path2_experiment.time, 'monotonic', Clock())
    partial = run_trial(candidate, data, prov, tmp_path / 'partial')
    assert partial['status'] == 'time_cap_reached' and len(partial['epochs']) == 1
    monkeypatch.setattr(path2_experiment.time, 'monotonic', Clock())
    resumed = run_trial(candidate, data, prov, tmp_path / 'resumed', resume=tmp_path / 'partial' / 'last.pt')
    assert resumed['status'] == 'complete'
    assert [x['validation']['mse'] for x in resumed['epochs']] == [x['validation']['mse'] for x in full['epochs']]
    a = torch.load(tmp_path / 'uninterrupted' / 'last.pt', weights_only=True)
    b = torch.load(tmp_path / 'resumed' / 'last.pt', weights_only=True)
    assert torch.equal(a['shuffle_rng'], b['shuffle_rng'])
    assert all(torch.equal(a['model'][k], b['model'][k]) for k in a['model'])


def test_leakage_and_data_rejection(fixture, tmp_path):
    path = fixture / 'manifest.json'
    manifest = json.loads(path.read_text())
    manifest['prompts'][1]['group_id'] = 'a'
    mapper_sweep.write_json(path, manifest)
    with pytest.raises(ValueError, match='group leakage'):
        mapper_sweep.load_fixture(fixture)
    manifest['prompts'][1]['group_id'] = 'b'
    manifest['prompts'][1]['split'] = 'test'
    mapper_sweep.write_json(path, manifest)
    with pytest.raises(ValueError, match='no test data'):
        mapper_sweep.load_fixture(fixture)
    with pytest.raises(ValueError, match='only train and validation'):
        run_trial(spec(), {'train': (), 'validation': (), 'test': ()}, {'kind': 'synthetic_fixture_not_research'}, tmp_path / 'bad')
