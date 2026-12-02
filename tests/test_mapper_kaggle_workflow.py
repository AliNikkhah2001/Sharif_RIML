"""Fabricated CPU fixtures only: workflow software tests, never findings."""
import base64
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from src import build_mapper_kaggle, build_mapper_kaggle_integration, export_teacher_mapper, mapper_inference_sweep, mapper_sweep, real_teacher_dataset
from src.reno_teacher import REWARD_WEIGHTS, run_trajectory


@pytest.fixture(autouse=True)
def one_thread():
    old, deterministic = torch.get_num_threads(), torch.are_deterministic_algorithms_enabled()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)
    torch.use_deterministic_algorithms(deterministic)


def matrix(kind):
    return {'schema': 'mapper-sweep-v1', 'trials': [{
        'model': {'kind': kind, 'channels': 1, 'text_dim': 2, 'width': 4, 'latent_dim': 2, 'diffusion_steps': 8},
        'training': {'batch_size': 1, 'seed': 42}, 'epochs': 1, 'eval_seed': 7,
        'sample_steps': 4, 'wall_seconds_cap': 60}]}


@pytest.fixture
def teacher_export(tmp_path):
    rows = [{'id': 'p1', 'text': 'red cube', 'split': 'train', 'group_id': 'a', 'noise_seeds': ['1', '2']},
            {'id': 'p2', 'text': 'blue ball', 'split': 'validation', 'group_id': 'b', 'noise_seeds': ['3', '4']},
            {'id': 'p3', 'text': 'green cone', 'split': 'test', 'group_id': 'c', 'noise_seeds': ['5']}]
    manifest = {'schema': 'fixture', 'prompts': rows, 'source': {'revision': 'fixture'}}
    root = tmp_path / 'dataset'
    (root / 'records').mkdir(parents=True)
    raw = json.dumps(manifest).encode()
    (root / 'manifest.json').write_bytes(raw)
    provenance = {'manifest_raw_sha256': hashlib.sha256(raw).hexdigest(),
                  'model_revisions': {'sd_turbo': 'fixture'}, 'settings': {'embedding': 'fixture'}}
    (root / 'provenance.json').write_text(json.dumps(provenance))
    rewards = {name: (lambda image, prompt: (image ** 2).mean()) for name, _ in REWARD_WEIGHTS}
    for row in rows[:2]:
        for seed in row['noise_seeds']:
            z = torch.full((1, 1, 4, 4), float(seed))
            result = run_trajectory(z, row['text'], lambda x, prompt: x * .1, lambda x: x, rewards)
            real_teacher_dataset.create_record(root / 'records', manifest, (row['id'], seed), result, torch.ones(1, 2), provenance)
    export = tmp_path / 'export'
    export_teacher_mapper.export(root, export)
    return export


@pytest.mark.parametrize('kind,variants', [('m1', ['one_pass']), ('m2', ['prior_mean', 'prior_sample']),
                                           ('m3', ['ddim_1', 'ddim_2', 'ddim_4', 'ddim_8'])])
def test_export_train_infer(teacher_export, tmp_path, kind, variants):
    data, provenance = mapper_sweep.load_real_export(teacher_export)
    run = tmp_path / 'run'
    mapper_sweep.run_trial(matrix(kind), 0, data, provenance, run)
    result = mapper_inference_sweep.run(teacher_export, run, tmp_path / 'inference.json', mode='real')
    again = mapper_inference_sweep.run(teacher_export, run, tmp_path / 'inference2.json', mode='real')
    assert result['split'] == 'validation' and result['label'] == 'real_teacher_export_supplier_declared'
    assert [row['variant'] for row in result['results']] == variants
    assert all(len(row['examples']) == 2 for row in result['results'])
    assert [[e['latent_mse'] for e in row['examples']] for row in result['results']] == [
        [e['latent_mse'] for e in row['examples']] for row in again['results']]
    assert all(row['examples'][0]['prompt_id'] == 'p2' for row in result['results'])
    if kind == 'm3':
        assert len({row['examples'][0]['mapper_seed'] for row in result['results']}) == 1
    with pytest.raises(FileExistsError):
        mapper_inference_sweep.run(teacher_export, run, tmp_path / 'inference.json', mode='real')


def test_reject_changed_checkpoint_or_incomplete(teacher_export, tmp_path):
    data, provenance = mapper_sweep.load_real_export(teacher_export)
    run = tmp_path / 'run'
    mapper_sweep.run_trial(matrix('m1'), 0, data, provenance, run)
    payload = torch.load(run / 'best.pt', weights_only=True)
    payload['data_hash'] = 'changed'
    torch.save(payload, run / 'best.pt')
    with pytest.raises(ValueError, match='checkpoint hash'):
        mapper_inference_sweep.run(teacher_export, run, tmp_path / 'out', mode='real')
    metrics = mapper_sweep.read_json(run / 'metrics.json')
    metrics['best_checkpoint_sha256'] = mapper_sweep.digest(run / 'best.pt')
    mapper_sweep.write_json(run / 'metrics.json', metrics)
    with pytest.raises(ValueError, match='training data'):
        mapper_inference_sweep.run(teacher_export, run, tmp_path / 'out', mode='real')
    metrics['status'] = 'time_cap_reached'
    mapper_sweep.write_json(run / 'metrics.json', metrics)
    with pytest.raises(ValueError, match='completed trial'):
        mapper_inference_sweep.run(teacher_export, run, tmp_path / 'out', mode='real')


def test_builder_embeds_modules_and_no_submission(tmp_path, teacher_export):
    config = tmp_path / 'config.json'
    config.write_text(json.dumps(matrix('m3')))
    destination = tmp_path / 'notebook'
    hashes = build_mapper_kaggle.build(destination, config, 0, owner='user', run_tag='run1',
                                      dataset_source='user/data', teacher_mount='/kaggle/input/data/dataset')
    notebook = json.loads((destination / 'mapper.ipynb').read_text())
    namespace = {}
    exec(''.join(notebook['cells'][1]['source']), namespace)
    code = tmp_path / 'embedded'
    for name, entry in namespace['FILES'].items():
        raw = base64.b64decode(entry['data'], validate=True)
        assert hashlib.sha256(raw).hexdigest() == hashes[name]
        path = code / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
    metadata = json.loads((destination / 'kernel-metadata.json').read_text())
    assert metadata['dataset_sources'] == ['user/data'] and not metadata['enable_internet']
    runner = ''.join(notebook['cells'][2]['source'])
    assert 'src.mapper_inference_sweep' in runner
    compile(runner, '<kaggle-runner>', 'exec')
    assert 'inventory.json' in runner and 'SIGTERM' in runner and '--resume-from' in runner
    assert '--no-index' in runner and 'Kaggle output directory:' in runner
    # Import exactly the embedded package from a distinct working directory.
    import os
    env = {**os.environ, 'OMP_NUM_THREADS': '1', 'PYTHONPATH': str(code)}
    embedded_export = tmp_path / 'embedded-export'
    commands = [
        ['src.export_teacher_mapper', '--dataset', str(tmp_path / 'dataset'), '--output', str(embedded_export)],
        ['src.mapper_sweep', '--mode', 'real', '--data', str(embedded_export), '--config', str(code / 'matrix.json'),
         '--trial', '0', '--output', str(tmp_path / 'embedded-run'), '--device', 'cpu'],
        ['src.mapper_inference_sweep', '--mode', 'real', '--data', str(embedded_export), '--run', str(tmp_path / 'embedded-run'),
         '--output', str(tmp_path / 'embedded-inference.json'), '--device', 'cpu'],
    ]
    for command in commands:
        proc = subprocess.run([sys.executable, '-m', *command], cwd=code, env=env,
                              capture_output=True, text=True, timeout=30)
        assert proc.returncode == 0, proc.stderr
    assert json.loads((tmp_path / 'embedded-inference.json').read_text())['model_kind'] == 'm3'
    with pytest.raises(FileExistsError):
        build_mapper_kaggle.build(destination, config, 0, owner='user', run_tag='run1',
                                  dataset_source='user/data', teacher_mount='/kaggle/input/data/dataset')
    with pytest.raises(ValueError, match='teacher mount'):
        build_mapper_kaggle.build(tmp_path / 'bad', config, 0, owner='user', run_tag='run1',
                                  dataset_source='user/data', teacher_mount='/tmp/data')
    resumed = tmp_path / 'resumed-notebook'
    build_mapper_kaggle.build(resumed, config, 0, owner='user', run_tag='run2', dataset_source='user/data',
                              teacher_mount='/kaggle/input/data/dataset', resume_source='user/prior',
                              resume_mount='/kaggle/input/prior/mapper-run1/trial', wheel_source='user/wheels',
                              wheel_mount='/kaggle/input/wheels', device='cpu', tensorboard='required')
    metadata = json.loads((resumed / 'kernel-metadata.json').read_text())
    assert metadata['dataset_sources'] == ['user/data', 'user/prior', 'user/wheels']
    assert not metadata['enable_gpu'] and not metadata['enable_internet']
    with pytest.raises(ValueError, match='source and mount'):
        build_mapper_kaggle.build(tmp_path / 'bad-resume', config, 0, owner='user', run_tag='run3',
                                  dataset_source='user/data', teacher_mount='/kaggle/input/data/dataset',
                                  resume_mount='/kaggle/input/prior/trial')
    wheelhouse = tmp_path / 'wheelhouse'
    wheelhouse.mkdir()
    (wheelhouse / 'dummy-1-py3-none-any.whl').write_bytes(b'test wheel bytes')
    embedded = tmp_path / 'embedded-wheels'
    hashes = build_mapper_kaggle.build(embedded, config, 0, owner='user', run_tag='wheels',
                                       dataset_source='user/data', teacher_mount='/kaggle/input/data/dataset',
                                       wheel_dir=wheelhouse)
    assert hashes['wheels/dummy-1-py3-none-any.whl'] == hashlib.sha256(b'test wheel bytes').hexdigest()
