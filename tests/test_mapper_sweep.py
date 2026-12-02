"""Synthetic software checks only; no findings or real teacher claims."""
import copy
import json
import os
import subprocess
import sys
import pytest
import torch
from safetensors.torch import save_file

from src import mapper_sweep as sweep
from src.mapper_training import MapperTrainer, load_mapper


@pytest.fixture(autouse=True)
def single_thread():
    previous = torch.get_num_threads()
    deterministic = torch.are_deterministic_algorithms_enabled()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)
    torch.use_deterministic_algorithms(deterministic)


@pytest.fixture
def fixture_data(tmp_path):
    root = tmp_path / 'fixture'
    root.mkdir()
    manifest = {'schema': 'mapper-synthetic-fixture-v1', 'prompts': [
        {'id': 'p1', 'text': 'red tree', 'split': 'train', 'group_id': 'a', 'noise_seeds': ['1', '2']},
        {'id': 'p2', 'text': 'blue car', 'split': 'validation', 'group_id': 'b', 'noise_seeds': ['3']},
    ], 'files': {}}
    for split, n in [('train', 2), ('validation', 1)]:
        z = torch.arange(n * 16, dtype=torch.float32).reshape(n, 1, 4, 4) / 10
        path = root / (split + '.safetensors')
        save_file({'initial_latent': z, 'optimized_latent': z + .1,
                   'prompt_embedding': torch.ones(n, 2)}, str(path))
        manifest['files'][split] = sweep.digest(path)
    sweep.write_json(root / 'manifest.json', manifest)
    return root


@pytest.fixture
def real_export(fixture_data):
    """Fabricated data with the real interface for adapter tests, never findings."""
    path = fixture_data / 'manifest.json'
    manifest = sweep.read_json(path)
    manifest['schema'] = 'mapper-real-export-v1'
    manifest['provenance'] = {'source': {'name': 'test-only', 'revision': 'test-only'},
                              'teacher': {'name': 'test-only', 'revision': 'test-only', 'configuration': {'steps': 2}},
                              'text_encoder': {'name': 'test-only', 'revision': 'test-only', 'pooling': 'mean'},
                              'split': {'design': 'bounded-test-only'}}
    sweep.write_json(path, manifest)
    return fixture_data


def matrix(kind='m1'):
    return {'schema': 'mapper-sweep-v1', 'trials': [{
        'model': {'kind': kind, 'channels': 1, 'text_dim': 2, 'width': 4,
                  'latent_dim': 2, 'diffusion_steps': 4},
        'training': {'batch_size': 1, 'seed': 42}, 'epochs': 2, 'eval_seed': 7,
        'sample_steps': 2, 'wall_seconds_cap': 60}]}


@pytest.mark.parametrize('kind', ['m1', 'm2', 'm3'])
def test_trial_reproducible_and_checkpoints(fixture_data, tmp_path, kind):
    data, provenance = sweep.load_fixture(fixture_data)
    first = sweep.run_trial(matrix(kind), 0, data, provenance, tmp_path / 'run1')
    second = sweep.run_trial(matrix(kind), 0, data, provenance, tmp_path / 'run2')
    assert first['status'] == 'complete'
    assert len(first['epochs']) == 2
    assert first['label'] == 'synthetic_fixture_not_research'
    assert [x['validation_mse'] for x in first['epochs']] == [x['validation_mse'] for x in second['epochs']]
    assert first['best_validation_mse'] == min(x['validation_mse'] for x in first['epochs'])
    best = MapperTrainer.load(tmp_path / 'run1' / 'best.pt', data['train'])
    assert best.evaluate_mse(data['validation'], seed=7, sample_steps=2, prior_mean=False) == pytest.approx(first['best_validation_mse'])
    assert load_mapper(tmp_path / 'run1' / 'last.pt').config.kind == kind
    config = json.loads((tmp_path / 'run1' / 'config.json').read_text())
    assert config['hardware']['device'] == 'cpu' and config['source_sha256']
    checkpoint = torch.load(tmp_path / 'run1' / 'best.pt', weights_only=True)
    metadata = checkpoint['metadata']
    assert metadata['trial'] == matrix(kind)['trials'][0]
    assert metadata['seeds'] == {'model': 42, 'shuffle': 43, 'loss': 44, 'validation': 7}
    assert metadata['source_sha256'] == config['source_sha256']
    assert metadata['runtime']['device'] == 'cpu'
    assert metadata['runtime']['runtime_library_versions']['torch']
    assert metadata['runtime']['source_sha256']['mapper_training.py']
    records = [json.loads(line) for line in (tmp_path / 'run1' / 'metrics.jsonl').read_text().splitlines()]
    assert len([r for r in records if r['kind'] == 'train']) == 4
    assert len([r for r in records if r['kind'] == 'validation']) == 2
    with pytest.raises(FileExistsError):
        sweep.run_trial(matrix(kind), 0, data, provenance, tmp_path / 'run1')


def test_tensorboard_events(fixture_data, tmp_path):
    # This is a required integration test in the documented dev environment:
    # broken TensorBoard imports must fail rather than silently skip.
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    data, prov = sweep.load_fixture(fixture_data)
    root = tmp_path / 'tb'
    sweep.run_trial(matrix(), 0, data, prov, root, tensorboard='required')
    files = list((root / 'tensorboard').glob('events.out.tfevents.*'))
    assert files and all(path.stat().st_size > 0 for path in files)
    events = EventAccumulator(str(root / 'tensorboard')).Reload()
    records = [json.loads(line) for line in (root / 'metrics.jsonl').read_text().splitlines()]
    for kind, metric, count in [('train', 'loss', 4), ('validation', 'mse', 2)]:
        scalars = events.Scalars(f'{kind}/{metric}')
        expected = [record for record in records if record['kind'] == kind]
        assert len(scalars) == len(expected) == count
        assert [scalar.step for scalar in scalars] == [record['step'] for record in expected]
        assert [scalar.value for scalar in scalars] == pytest.approx([record[metric] for record in expected])


def test_tensorboard_optional_fallback(fixture_data, tmp_path, monkeypatch):
    import builtins
    data, prov = sweep.load_fixture(fixture_data)
    original_import = builtins.__import__
    def missing(name, *args, **kwargs):
        if name == 'torch.utils.tensorboard':
            raise ImportError('simulated missing tensorboard')
        return original_import(name, *args, **kwargs)
    monkeypatch.setattr(builtins, '__import__', missing)
    with pytest.warns(RuntimeWarning, match='TensorBoard unavailable'):
        sweep.run_trial(matrix(), 0, data, prov, tmp_path / 'fallback')
    assert (tmp_path / 'fallback' / 'metrics.jsonl').read_text().count('\n') == 6
    with pytest.raises(RuntimeError, match='install the tensorboard dependency'):
        sweep.run_trial(matrix(), 0, data, prov, tmp_path / 'required', tensorboard='required')
    sweep.run_trial(matrix(), 0, data, prov, tmp_path / 'off', tensorboard='off')
    assert not (tmp_path / 'off' / 'tensorboard').exists()


def test_no_test_access_and_reject_cross_split_leakage(fixture_data):
    manifest_path = fixture_data / 'manifest.json'
    manifest = sweep.read_json(manifest_path)
    manifest['prompts'][1]['group_id'] = 'a'
    sweep.write_json(manifest_path, manifest)
    with pytest.raises(ValueError, match='group leakage'):
        sweep.load_fixture(fixture_data)
    manifest['prompts'][1]['group_id'] = 'b'
    manifest['prompts'][1]['text'] = 'RED tree'
    sweep.write_json(manifest_path, manifest)
    with pytest.raises(ValueError, match='duplicate normalized'):
        sweep.load_fixture(fixture_data)
    manifest['prompts'][1]['split'] = 'test'
    sweep.write_json(manifest_path, manifest)
    with pytest.raises(ValueError, match='no test data'):
        sweep.load_fixture(fixture_data)


def test_hash_mismatch_missing_and_unreleased(fixture_data, tmp_path):
    path = fixture_data / 'validation.safetensors'
    path.write_bytes(path.read_bytes() + b'x')
    with pytest.raises(ValueError, match='hash mismatch'):
        sweep.load_fixture(fixture_data)
    path.unlink()
    with pytest.raises(FileNotFoundError):
        sweep.load_fixture(fixture_data)
    with pytest.raises(ValueError, match='unknown data provenance'):
        sweep.run_trial(matrix(), 0, {}, {}, tmp_path / 'nope')
    with pytest.raises(ValueError, match='real manifest must contain'):
        sweep.load_real_export(fixture_data)


def test_real_export_label_and_supplier_provenance(real_export, tmp_path):
    data, prov = sweep.load_real_export(real_export)
    assert prov['kind'] == 'real_teacher_export_supplier_declared'
    assert prov['declared_provenance']['split'] == {'design': 'bounded-test-only'}
    assert 'independent review' in prov['verification_limitations']
    result = sweep.run_trial(matrix(), 0, data, prov, tmp_path / 'run')
    assert result['label'] == 'real_teacher_export_supplier_declared'
    record = sweep.read_json(tmp_path / 'run' / 'config.json')
    assert record['provenance'] == prov
    with pytest.raises(ValueError, match='synthetic fixture'):
        sweep.load_fixture(real_export)


def test_real_cli_without_test_file(real_export, tmp_path):
    config = tmp_path / 'sweep.json'
    sweep.write_json(config, matrix())
    proc = subprocess.run([sys.executable, '-m', 'src.mapper_sweep', '--mode', 'real', '--data', str(real_export),
                           '--config', str(config), '--trial', '0', '--output', str(tmp_path / 'cli'), '--device', 'cpu'],
                          capture_output=True, text=True, env={**os.environ, 'OMP_NUM_THREADS': '1'}, timeout=30)
    assert proc.returncode == 0, proc.stderr
    assert json.loads(proc.stdout)['label'] == 'real_teacher_export_supplier_declared'


def test_real_provenance_is_required(real_export):
    path = real_export / 'manifest.json'
    manifest = sweep.read_json(path)
    del manifest['provenance']['teacher']['revision']
    sweep.write_json(path, manifest)
    with pytest.raises(ValueError, match='teacher.revision'):
        sweep.load_real_export(real_export)


@pytest.mark.parametrize('mutation, error', [
    ('test', 'no test data'), ('test_file', 'no test data'),
    ('group', 'group leakage'), ('text', 'duplicate normalized'),
    ('seed', 'duplicate seed'), ('missing_split', 'row count mismatch'),
])
def test_real_split_checks(real_export, mutation, error):
    path = real_export / 'manifest.json'
    manifest = sweep.read_json(path)
    rows = manifest['prompts']
    if mutation == 'test':
        rows[1]['split'] = 'test'
    elif mutation == 'test_file':
        manifest['files']['test'] = 'a' * 64
    elif mutation == 'group':
        rows[1]['group_id'] = rows[0]['group_id']
    elif mutation == 'text':
        rows[1]['text'] = rows[0]['text'].upper()
    elif mutation == 'seed':
        rows[1]['noise_seeds'] = rows[0]['noise_seeds'][:1]
    else:
        rows.pop()
    sweep.write_json(path, manifest)
    with pytest.raises(ValueError, match=error):
        sweep.load_real_export(real_export)


def test_real_hash_and_shape_checks(real_export):
    path = real_export / 'validation.safetensors'
    path.write_bytes(path.read_bytes() + b'x')
    with pytest.raises(ValueError, match='hash mismatch'):
        sweep.load_real_export(real_export)
    save_file({'initial_latent': torch.ones(1, 1, 3, 4),
               'optimized_latent': torch.ones(1, 1, 3, 4),
               'prompt_embedding': torch.ones(1, 2)}, str(path))
    manifest_path = real_export / 'manifest.json'
    manifest = sweep.read_json(manifest_path)
    manifest['files']['validation'] = sweep.digest(path)
    sweep.write_json(manifest_path, manifest)
    with pytest.raises(ValueError, match='shapes differ'):
        sweep.load_real_export(real_export)


def test_real_embeddings_consistent_per_prompt(real_export):
    path = real_export / 'train.safetensors'
    z = torch.zeros(2, 1, 4, 4)
    save_file({'initial_latent': z, 'optimized_latent': z.clone(), 'prompt_embedding': torch.tensor([[1., 2.], [1., 3.]])}, str(path))
    manifest_path = real_export / 'manifest.json'
    manifest = sweep.read_json(manifest_path)
    manifest['files']['train'] = sweep.digest(path)
    sweep.write_json(manifest_path, manifest)
    with pytest.raises(ValueError, match='inconsistent embeddings'):
        sweep.load_real_export(real_export)


def test_m2_validation_samples_seeded_prior(fixture_data, tmp_path, monkeypatch):
    data, prov = sweep.load_fixture(fixture_data)
    calls = []
    original = MapperTrainer.evaluate_mse
    def record(self, *args, **kwargs):
        calls.append(kwargs)
        return original(self, *args, **kwargs)
    monkeypatch.setattr(MapperTrainer, 'evaluate_mse', record)
    sweep.run_trial(matrix('m2'), 0, data, prov, tmp_path / 'm2')
    assert len(calls) == 2 and all(x['prior_mean'] is False and x['seed'] == 7 for x in calls)
    trainer = MapperTrainer.load(tmp_path / 'm2' / 'best.pt', data['train'])
    same1 = original(trainer, data['validation'], seed=7, sample_steps=2, prior_mean=False)
    same2 = original(trainer, data['validation'], seed=7, sample_steps=2, prior_mean=False)
    other = original(trainer, data['validation'], seed=8, sample_steps=2, prior_mean=False)
    assert same1 == same2 and same1 != other


def test_invalid_config_and_data(fixture_data, tmp_path):
    data, prov = sweep.load_fixture(fixture_data)
    bad = copy.deepcopy(matrix())
    bad['trials'][0]['sample_steps'] = 5
    with pytest.raises(ValueError, match='sample_steps'):
        sweep.run_trial(bad, 0, data, prov, tmp_path / 'a')
    with pytest.raises(ValueError, match='only train and validation'):
        sweep.run_trial(matrix(), 0, {**data, 'test': data['validation']}, prov, tmp_path / 'b')
    with pytest.raises(ValueError, match='out of range'):
        sweep.trial_spec(matrix(), 10)


def test_failure_is_not_reported_complete(fixture_data, tmp_path, monkeypatch):
    data, prov = sweep.load_fixture(fixture_data)
    def fail(_self):
        raise FloatingPointError('controlled failure')
    monkeypatch.setattr(MapperTrainer, 'train_step', fail)
    with pytest.raises(FloatingPointError, match='controlled failure'):
        sweep.run_trial(matrix(), 0, data, prov, tmp_path / 'failed')
    assert sweep.read_json(tmp_path / 'failed' / 'metrics.json')['status'] == 'failed'


@pytest.mark.parametrize('kind', ['m1', 'm2', 'm3'])
def test_interruption_resume_exact(fixture_data, tmp_path, kind):
    data, prov = sweep.load_fixture(fixture_data)
    whole = tmp_path / 'whole'
    interrupted = tmp_path / 'interrupted'
    resumed = tmp_path / 'resumed'
    sweep.run_trial(matrix(kind), 0, data, prov, whole, tensorboard='off')
    calls = 0
    def stop():
        nonlocal calls
        calls += 1
        return calls == 2  # stop after the first batch, mid-epoch
    result = sweep.run_trial(matrix(kind), 0, data, prov, interrupted, tensorboard='off', stop_requested=stop)
    assert result['status'] == 'time_cap_reached' and not result['epochs']
    result = sweep.run_trial(matrix(kind), 0, data, prov, resumed, tensorboard='off', resume_from=interrupted)
    expected = sweep.read_json(whole / 'metrics.json')
    assert result['status'] == 'complete'
    for a, b in zip(result['epochs'], expected['epochs']):
        assert {k: v for k, v in a.items() if k != 'elapsed_seconds'} == {k: v for k, v in b.items() if k != 'elapsed_seconds'}
    a = torch.load(whole / 'last.pt', weights_only=True)
    b = torch.load(resumed / 'last.pt', weights_only=True)
    assert all(torch.equal(a['model'][key], b['model'][key]) for key in a['model'])
    assert torch.equal(a['shuffle_rng'], b['shuffle_rng']) and torch.equal(a['loss_rng'], b['loss_rng'])
    assert a['optimizer']['state'].keys() == b['optimizer']['state'].keys()
    for key in a['optimizer']['state']:
        for field in a['optimizer']['state'][key]:
            assert torch.equal(a['optimizer']['state'][key][field], b['optimizer']['state'][key][field])
    with pytest.raises(FileExistsError):
        sweep.run_trial(matrix(kind), 0, data, prov, resumed, tensorboard='off', resume_from=interrupted)
    changed = copy.deepcopy(data)
    changed['validation'][0][0, 0, 0, 0] += 1
    with pytest.raises(ValueError, match='identity differs'):
        sweep.run_trial(matrix(kind), 0, changed, prov, tmp_path / 'wrong', tensorboard='off', resume_from=interrupted)


def test_corrupted_latest_snapshot_falls_back(fixture_data, tmp_path):
    data, prov = sweep.load_fixture(fixture_data)
    first = tmp_path / 'first'
    sweep.run_trial(matrix(), 0, data, prov, first, tensorboard='off')
    snapshots = sorted((first / 'snapshots').glob('step-*'))
    (snapshots[-1] / 'last.pt').write_bytes(b'corrupt')
    result = sweep.run_trial(matrix(), 0, data, prov, tmp_path / 'fallback', tensorboard='off', resume_from=first)
    assert result['status'] == 'complete' and len(result['epochs']) == 2


def test_timeout_records_failure_status(fixture_data, tmp_path, monkeypatch):
    data, prov = sweep.load_fixture(fixture_data)
    clock = iter([0., 100., 101.])
    monkeypatch.setattr(sweep.time, 'monotonic', lambda: next(clock))
    result = sweep.run_trial(matrix(), 0, data, prov, tmp_path / 'timeout')
    assert result['status'] == 'time_cap_reached'
    assert result['best_validation_mse'] is None
    assert (tmp_path / 'timeout' / 'last.pt').exists()
    assert not (tmp_path / 'timeout' / 'best.pt').exists()
