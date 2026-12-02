"""Synthetic CPU software checks only, never research findings."""
import copy
import json

import pytest
import torch
from safetensors.torch import save_file

from src.mapper_sweep import digest
from src.path5_experiment import load_model, run, bootstrap
from src.path5_compare import compare, select_mixture
from src.path5_mixture import Path5Config, make_model


@pytest.fixture(autouse=True)
def one_thread():
    n = torch.get_num_threads()
    deterministic = torch.are_deterministic_algorithms_enabled()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(n)
    torch.use_deterministic_algorithms(deterministic)


@pytest.fixture
def fixture(tmp_path):
    root = tmp_path / 'data'
    root.mkdir()
    manifest = {'schema': 'mapper-synthetic-fixture-v1', 'prompts': [
        {'id': 't', 'text': 'red car', 'split': 'train', 'group_id': 'a', 'noise_seeds': ['1', '2']},
        {'id': 'v', 'text': 'blue tree', 'split': 'validation', 'group_id': 'b', 'noise_seeds': ['3', '4']},
        {'id': 'w', 'text': 'green hill', 'split': 'validation', 'group_id': 'c', 'noise_seeds': ['5']}], 'files': {}}
    for split, n in [('train', 2), ('validation', 3)]:
        g = torch.Generator().manual_seed(n)
        z = torch.randn(n, 1, 4, 4, generator=g)
        save_file({'initial_latent': z, 'optimized_latent': z + 0.1, 'prompt_embedding': torch.ones(n, 2)}, str(root / f'{split}.safetensors'))
        manifest['files'][split] = digest(root / f'{split}.safetensors')
    (root / 'manifest.json').write_text(json.dumps(manifest))
    return root


def trial(kind):
    t = {'kind': kind, 'seed': 4, 'batch_size': 2, 'learning_rate': 0.001, 'width': 4, 'epochs': 1, 'eval_seed': 7}
    if kind == 'path5':
        t.update(components=2, noise_std=.25, gate_balance=.01, rank_weight=.2, min_diversity=0., calibration=[{'count': 1, 'noise_scale': 1., 'policy': 'first'}, {'count': 3, 'noise_scale': 1., 'policy': 'ranker'}])
    else:
        t.update(latent_dim=2, diffusion_steps=4, comparison_count=3, sample_steps=2)
    return {'schema': 'path5-sweep-v1', 'trials': [t]}


@pytest.mark.parametrize('kind', ['path5', 'm2', 'm3'])
def test_run_and_reload(fixture, tmp_path, kind):
    selected = run(fixture, trial(kind), 0, tmp_path / kind, fixture=True)
    assert selected['metrics']['mse']['groups'] == 2
    model, policy, seed = load_model(tmp_path / kind / 'path5_model.pt')
    assert seed == 7 and policy == selected['setting']
    result = json.loads((tmp_path / kind / 'path5_results.json').read_text())
    assert result['label'] == 'synthetic_fixture_not_research'
    assert len(result['selected']['metrics']['records']) == 3
    assert len(result['checkpoint_sha256']) == 64
    if kind == 'path5':
        z = torch.zeros(1, 1, 4, 4)
        text = torch.zeros(1, 2)
        a, info = model.select(z, text, sample_id='x', seed=seed, **policy)
        b, info2 = model.select(z, text, sample_id='x', seed=seed, **policy)
        assert torch.equal(a, b) and info == info2
        assert len(info['seeds']) == policy['count']
    else:
        assert (tmp_path / kind / 'path5_trainer.pt').exists()


@pytest.mark.parametrize('kind', ['path5', 'm2', 'm3'])
def test_mid_epoch_resume_matches_uninterrupted(fixture, tmp_path, kind):
    config = trial(kind)
    config['trials'][0]['epochs'] = 3
    config['trials'][0]['batch_size'] = 1
    full = run(fixture, config, 0, tmp_path / 'full', fixture=True)
    partial = run(fixture, config, 0, tmp_path / 'partial', fixture=True, stop_after_steps=1)
    assert partial['status'] == 'interrupted'
    resumed = run(fixture, config, 0, tmp_path / 'resumed', fixture=True, resume=tmp_path / 'partial' / 'last.pt')
    assert full == resumed
    for name in ('last.pt', 'path5_model.pt'):
        a = torch.load(tmp_path / 'full' / name, weights_only=True)
        b = torch.load(tmp_path / 'resumed' / name, weights_only=True)
        for key in a['model']: assert torch.equal(a['model'][key], b['model'][key])
    last_a = torch.load(tmp_path / 'full' / 'last.pt', weights_only=True)
    last_b = torch.load(tmp_path / 'resumed' / 'last.pt', weights_only=True)
    assert last_a['step'] == last_b['step'] and torch.equal(last_a['shuffle_rng'], last_b['shuffle_rng']) and torch.equal(last_a['loss_rng'], last_b['loss_rng'])
    for key in last_a['optimizer']['state']:
        for field, value in last_a['optimizer']['state'][key].items():
            other = last_b['optimizer']['state'][key][field]
            assert torch.equal(value, other) if isinstance(value, torch.Tensor) else value == other
    a = json.loads((tmp_path / 'full' / 'path5_results.json').read_text())
    b = json.loads((tmp_path / 'resumed' / 'path5_results.json').read_text())
    assert a['history'] == b['history'] and a['validation'] == b['validation']
    changed = copy.deepcopy(config); changed['trials'][0]['eval_seed'] += 1
    with pytest.raises(ValueError, match='checkpoint mismatch'):
        run(fixture, changed, 0, tmp_path / 'bad', fixture=True, resume=tmp_path / 'partial' / 'last.pt')


def test_selection_is_validation_only_and_reproducible(fixture, tmp_path):
    config = trial('path5')
    a = run(fixture, config, 0, tmp_path / 'one', fixture=True)
    b = run(fixture, config, 0, tmp_path / 'two', fixture=True)
    assert a == b
    # No test tensors are needed or read.
    manifest = json.loads((fixture / 'manifest.json').read_text())
    manifest['prompts'][1]['group_id'] = 'a'
    (fixture / 'manifest.json').write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match='group leakage'):
        run(fixture, config, 0, tmp_path / 'leak', fixture=True)


def test_diversity_floor_and_seed_independence(fixture, tmp_path):
    config = trial('path5')
    config['trials'][0]['min_diversity'] = 1e20
    with pytest.raises(ValueError, match='minimum diversity'):
        run(fixture, config, 0, tmp_path / 'fail', fixture=True)
    model = make_model(Path5Config(1, 2, width=4, components=2), 4).eval()
    z, text = torch.zeros(1, 1, 4, 4), torch.zeros(1, 2)
    a, _, seeds, _ = model.candidates(z, text, sample_id='id', seed=9, count=3)
    b, _, _, _ = model.candidates(z, text, sample_id='id', seed=9, count=1)
    assert torch.equal(a[:1], b) and len(set(seeds)) == 3
    assert not torch.equal(a[0], a[1])


def test_compare_paired(fixture, tmp_path):
    for kind in ('path5', 'm2', 'm3'):
        run(fixture, trial(kind), 0, tmp_path / kind, fixture=True)
    result = compare([tmp_path / k for k in ('path5', 'm2', 'm3')])
    assert [r['comparator'] for r in result] == ['m2', 'm3']
    assert result[0]['paired_mse_difference_reference_minus_comparator']['groups'] == 2


@pytest.mark.parametrize('row_index', [0, 1])
def test_missing_group_id_rejected(fixture, tmp_path, row_index):
    manifest = json.loads((fixture / 'manifest.json').read_text())
    del manifest['prompts'][row_index]['group_id']
    (fixture / 'manifest.json').write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match='group_id'):
        run(fixture, trial('path5'), 0, tmp_path / 'missing-group', fixture=True)


@pytest.mark.parametrize('components', [1, 2, 4])
def test_joint_mixture_likelihood_matches_torch_distribution(components):
    model = make_model(Path5Config(1, 2, width=4, components=components), 4)
    z, text = torch.randn(2, 1, 2, 2), torch.randn(2, 2)
    target = z + torch.randn_like(z)
    means, variance, logits = model(z, text)
    delta = (target - z - model.delta_mean) / model.delta_std
    dist = torch.distributions.MixtureSameFamily(
        torch.distributions.Categorical(logits=logits),
        torch.distributions.Independent(torch.distributions.Normal(means, variance.sqrt()), 3))
    torch.testing.assert_close(model.log_prob(z, text, target), dist.log_prob(delta))
    assert (variance >= model.config.noise_std ** 2).all()
    loss, _ = model.loss(z, text, target, torch.Generator().manual_seed(7))
    loss.backward()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())


def test_unranked_inference_does_not_call_ranker():
    model = make_model(Path5Config(1, 2, width=4, components=1), 4).eval()
    def forbidden(*args):
        raise AssertionError('ranker called')
    model.rank = forbidden
    out, info = model.select(torch.zeros(1, 1, 4, 4), torch.zeros(1, 2), sample_id='x', seed=1, count=1, noise_scale=1., policy='first')
    assert out.shape == (1, 1, 4, 4) and info['predicted_errors'] == []


def test_reported_component_and_draw_grid():
    from pathlib import Path
    trials = json.loads(Path('configs/path5_sweep.json').read_text())['trials']
    paths = [t for t in trials if t['kind'] == 'path5']
    assert {t['components'] for t in paths} == {1, 2, 4}
    assert all(t['calibration'] == [{'count': 1, 'noise_scale': 1.0, 'policy': 'first'}] for t in paths)
    assert all(t['gate_balance'] == t['rank_weight'] == 0 for t in paths)


def test_select_mixture_requires_predeclared_metric_and_matched_trials(fixture, tmp_path):
    cfg = trial('path5')
    cfg['trials'][0].update(gate_balance=0., rank_weight=0., calibration=[{'count': 1, 'noise_scale': 1.0, 'policy': 'first'}])
    paths = []
    for k in (1, 2, 4):
        cfg['trials'][0]['components'] = k
        path = tmp_path / str(k)
        run(fixture, copy.deepcopy(cfg), 0, path, fixture=True)
        paths.append(path)
    for metric in ('mse', 'likelihood'):
        result = select_mixture(paths, metric)
        values = [r['value'] for r in result['candidates']]
        assert result['winner']['value'] == (min(values) if metric == 'mse' else max(values))
    with pytest.raises(ValueError, match='metric'):
        select_mixture(paths, 'other')
    with pytest.raises(ValueError, match='duplicate'):
        select_mixture([paths[0], paths[0]], 'mse')


def test_group_bootstrap_averages_groups():
    result = bootstrap([0., 2., 8.], ['a', 'a', 'b'], draws=50)
    assert result['group_mean'] == 4.5
    assert result['groups'] == 2
