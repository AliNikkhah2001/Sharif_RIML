import json
from pathlib import Path

import pytest
import torch

from src.path3_refinement import (Refinement, category_summary, choose_threshold, infer, run, synthetic,
                                  trajectory, validate_checkpoint)


@pytest.fixture(autouse=True)
def threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def config():
    return json.loads(Path('configs/path3_sweep.json').read_text())['trials'][0]


def test_shared_steps_detached_risk_and_target_free_inference():
    data, _ = synthetic()
    z, p, y = data['train']
    model = Refinement(2, 3, 4, 0.1)
    loss, _, _ = model.training_loss(z, p, y, 0.1)
    loss.backward()
    assert all(x.grad is not None and torch.isfinite(x.grad).all() for x in model.parameters())
    states, risks = trajectory(model, z[:1], p[:1])
    for n in range(1, 5):
        out, actual = infer(model, z[:1], p[:1], 'fixed', fixed_steps=n)
        assert actual == n
        torch.testing.assert_close(out, states[:, n - 1])
    out, steps = infer(model, z[:1], p[:1], 'adaptive', threshold=1e9)
    assert steps == 1
    torch.testing.assert_close(out, states[:, 0])
    assert risks.shape == (1, 4)
    out, steps = infer(model, z[:1], p[:1], 'adaptive', threshold=0., max_steps=2)
    assert steps <= 2
    torch.testing.assert_close(out, states[:, steps - 1])
    with pytest.raises(ValueError, match='maximum step'):
        infer(model, z[:1], p[:1], 'adaptive', threshold=0., max_steps=5)


def test_threshold_respects_early_stop_and_budget():
    states = torch.tensor([[[[1.]], [[2.]], [[3.]], [[4.]]], [[[1.]], [[2.]], [[3.]], [[4.]]]])
    risks = torch.tensor([[0.1, 0.2, 0.3, 0.4], [0.8, 0.1, 0.3, 0.4]])
    target = torch.tensor([[[1.]], [[2.]]])
    threshold, rows = choose_threshold(states, risks, target, [0.05, 0.5], 2.0)
    assert threshold == 0.5
    assert rows[1]['mean_steps'] == 1.5 and rows[1]['mse'] == 0
    with pytest.raises(ValueError, match='no threshold'):
        choose_threshold(states, risks, target, [0.0], 2)


def test_smoke_checkpoint_and_random_histogram(tmp_path):
    data, provenance = synthetic()
    result = run(data, provenance, config(), tmp_path / 'run')
    assert result['status'] == 'complete'
    assert result['label'] == 'synthetic_smoke_not_research'
    policies = result['validation_policies']
    assert policies['adaptive']['step_histogram'] == policies['random_matched_histogram']['step_histogram']
    assert policies['adaptive_2']['step_histogram'] == policies['random_matched_histogram_2']['step_histogram']
    assert all(row['steps'] <= 2 for row in policies['adaptive_2']['examples'])
    assert result['threshold_candidates_2']
    groups = category_summary(policies, ['a', 'a', 'b', 'b'])
    assert groups['adaptive']['a']['step_histogram'] == {str(i): sum(r['steps'] == i for r in policies['adaptive']['examples'][:2]) for i in range(1, 5)}
    assert result['best_checkpoint_sha256']
    model, checkpoint = validate_checkpoint(tmp_path / 'run' / 'best.pt', config=config())
    assert checkpoint['epoch'] in (1, 2)
    with pytest.raises(ValueError, match='configuration mismatch'):
        validate_checkpoint(tmp_path / 'run' / 'best.pt', config={})
    with pytest.raises(ValueError, match='data mismatch'):
        validate_checkpoint(tmp_path / 'run' / 'best.pt', data_hash='wrong')
    payload = torch.load(tmp_path / 'run' / 'best.pt', weights_only=True)
    payload['model']['scale'] = torch.tensor(float('nan'))
    torch.save(payload, tmp_path / 'broken.pt')
    with pytest.raises(ValueError, match='nonfinite'):
        validate_checkpoint(tmp_path / 'broken.pt')


def test_deterministic_repeated_runs_and_no_test(tmp_path):
    data, provenance = synthetic()
    first = run(data, provenance, config(), tmp_path / 'a')
    second = run(data, provenance, config(), tmp_path / 'b')
    assert first['epochs'] == second['epochs']
    assert first['threshold'] == second['threshold']
    for name in first['validation_policies']:
        assert [x['mse'] for x in first['validation_policies'][name]['examples']] == [x['mse'] for x in second['validation_policies'][name]['examples']]
    with pytest.raises(ValueError, match='only train and validation'):
        run({**data, 'test': data['validation']}, provenance, config(), tmp_path / 'bad')


def test_resume_mid_epoch_replays_exactly_and_rejects_mismatch(tmp_path):
    data, provenance = synthetic()
    cfg = config()
    full = run(data, provenance, cfg, tmp_path / 'full')
    interrupted = run(data, provenance, cfg, tmp_path / 'partial', stop_after_steps=1)
    assert interrupted['status'] == 'interrupted'
    resumed = run(data, provenance, cfg, tmp_path / 'resumed', resume=tmp_path / 'partial' / 'last.pt')
    assert full['epochs'] == resumed['epochs']
    assert full['best_epoch'] == resumed['best_epoch'] and full['threshold'] == resumed['threshold']
    for name in ('last.pt', 'best.pt'):
        a = torch.load(tmp_path / 'full' / name, weights_only=True)
        b = torch.load(tmp_path / 'resumed' / name, weights_only=True)
        for key in a['model']: assert torch.equal(a['model'][key], b['model'][key])
    last_a = torch.load(tmp_path / 'full' / 'last.pt', weights_only=True)
    last_b = torch.load(tmp_path / 'resumed' / 'last.pt', weights_only=True)
    assert last_a['step'] == last_b['step'] and torch.equal(last_a['shuffle_rng'], last_b['shuffle_rng'])
    for key in last_a['optimizer']['state']:
        for field, value in last_a['optimizer']['state'][key].items():
            other = last_b['optimizer']['state'][key][field]
            assert torch.equal(value, other) if isinstance(value, torch.Tensor) else value == other
    assert full['validation_policies']['adaptive']['mse'] == resumed['validation_policies']['adaptive']['mse']
    modified = dict(data); modified['validation'] = tuple(x.clone() for x in data['validation'])
    modified['validation'][2][0, 0, 0, 0] += 1
    with pytest.raises(ValueError, match='validation_hash'):
        run(modified, provenance, cfg, tmp_path / 'wrong-data', resume=tmp_path / 'partial' / 'last.pt')
    changed = dict(cfg, random_seed=cfg['random_seed'] + 1)
    with pytest.raises(ValueError, match='checkpoint mismatch'):
        run(data, provenance, changed, tmp_path / 'wrong', resume=tmp_path / 'partial' / 'last.pt')


def test_invalid_configuration_and_shape_rejected(tmp_path):
    data, provenance = synthetic()
    bad = {**config(), 'batch_size': 0}
    with pytest.raises(ValueError, match='batch_size'):
        run(data, provenance, bad, tmp_path / 'bad')
    bad = {**config(), 'text_dim': 99}
    with pytest.raises(ValueError, match='shape'):
        run(data, provenance, bad, tmp_path / 'badshape')
