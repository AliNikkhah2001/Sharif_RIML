"""Fabricated local-only data and encoders; these tests are not research results."""
import base64
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest
import torch
from safetensors.torch import save_file

from src import build_token_routing_kaggle as builder, mapper_sweep, token_routing, token_sidecar_runner


@pytest.fixture
def example(tmp_path):
    model = tmp_path / 'snapshot'
    hashes = {}
    for name in token_sidecar_runner.REQUIRED:
        path = model / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('synthetic fixture bytes: ' + name)
        hashes[name] = mapper_sweep.digest(path)
    revision = token_sidecar_runner.SD_TURBO_REVISION
    policy = token_sidecar_runner.EMBEDDING_POLICY
    teacher = {'model_revisions': {'sd_turbo': revision}, 'model_hashes': {'sd_turbo': hashes},
               'settings': {'embedding': policy}}
    provenance = {'source': {'name': 'fixture', 'revision': 'fixture'},
                  'teacher': {'name': 'fixture', 'revision': 'fixture', 'configuration': {'fixture': True}, 'teacher_provenance': teacher},
                  'text_encoder': {'name': 'fixture', 'revision': revision, 'pooling': policy},
                  'split': {'design': 'synthetic'}}
    root = tmp_path / 'export'
    root.mkdir()
    files = {}
    for split, count in [('train', 2), ('validation', 1)]:
        z = torch.zeros(count, 2, 4, 4)
        path = root / f'{split}.safetensors'
        save_file({'initial_latent': z, 'optimized_latent': z + 1, 'prompt_embedding': torch.ones(count, 3)}, str(path))
        files[split] = mapper_sweep.digest(path)
    rows = [{'id': 'a', 'text': 'red car', 'split': 'train', 'group_id': 'a', 'noise_seeds': ['1', '2']},
            {'id': 'b', 'text': 'blue boat', 'split': 'validation', 'group_id': 'b', 'noise_seeds': ['3']}]
    mapper_sweep.write_json(root / 'manifest.json', {'schema': 'mapper-real-export-v1', 'prompts': rows, 'files': files, 'provenance': provenance})
    return root, model


FAKE_TRANSFORMERS = '''import torch
from types import SimpleNamespace
class CLIPTokenizer:
    model_max_length = 77
    @classmethod
    def from_pretrained(cls, *args, **kwargs):
        assert kwargs['local_files_only']
        return cls()
    def __call__(self, text, **kwargs):
        return {'input_ids': torch.ones(1, 77, dtype=torch.long), 'attention_mask': torch.ones(1, 77, dtype=torch.long)}
class CLIPTextModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(1, dtype=torch.float16))
        self.config = SimpleNamespace(use_attention_mask=False, max_position_embeddings=77, hidden_size=6)
    @classmethod
    def from_pretrained(cls, *args, **kwargs):
        assert kwargs['local_files_only'] and kwargs['variant'] == 'fp16'
        return cls()
    def forward(self, input_ids):
        assert not self.training and not self.weight.requires_grad
        return SimpleNamespace(last_hidden_state=input_ids.float().unsqueeze(-1).expand(-1, -1, 6), pooler_output=torch.ones(1, 3))
'''


def test_snapshot_rejects_mutation_revision_and_extra_files(example, tmp_path):
    export, model = example
    _, _, hashes = token_sidecar_runner.verify_snapshot(export, model)
    assert set(hashes) == token_sidecar_runner.REQUIRED
    target = model / 'tokenizer' / 'merges.txt'
    target.write_text('changed')
    with pytest.raises(ValueError, match='hash mismatch'):
        token_sidecar_runner.verify_snapshot(export, model)
    target.write_text('synthetic fixture bytes: tokenizer/merges.txt')
    (model / 'tokenizer' / 'unexpected.json').write_text('{}')
    with pytest.raises(ValueError, match='inventory differs'):
        token_sidecar_runner.verify_snapshot(export, model)
    (model / 'tokenizer' / 'unexpected.json').unlink()
    manifest = mapper_sweep.read_json(export / 'manifest.json')
    manifest['provenance']['text_encoder']['revision'] = 'other'
    mapper_sweep.write_json(export / 'manifest.json', manifest)
    with pytest.raises(ValueError, match='revision'):
        token_sidecar_runner.verify_snapshot(export, model)


def test_embedded_real_shape_fixture_end_to_end(example, tmp_path):
    export, model = example
    matrix = token_routing.stage_a_matrix({'kind': 'm1', 'channels': 2, 'text_dim': 3, 'width': 4},
            {'batch_size': 2, 'seed': 7}, epochs=1, eval_seed=8, sample_steps=1,
            wall_seconds_cap=60, token_dim=6, heads=2)
    config = tmp_path / 'matrix.json'
    config.write_text(json.dumps(matrix))
    kwargs = dict(owner='user', run_tag='stage', export_source='user/export', export_mount='/kaggle/input/export',
                  auxiliary_source='user/auxiliary', auxiliary_mount='/kaggle/input/auxiliary', watchdog_seconds=120)
    bundle = tmp_path / 'bundle'
    hashes = builder.build(bundle, kind='sidecar', **kwargs)
    notebook = json.loads((bundle / 'token_sidecar.ipynb').read_text())
    namespace = {}
    exec(''.join(notebook['cells'][1]['source']), namespace)
    code = tmp_path / 'embedded'
    for name, item in namespace['FILES'].items():
        raw = base64.b64decode(item['data'], validate=True)
        assert hashlib.sha256(raw).hexdigest() == item['sha256'] == hashes[name]
        path = code / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
    (code / 'transformers.py').write_text(FAKE_TRANSFORMERS)
    env = {**os.environ, 'PYTHONPATH': str(code), 'OMP_NUM_THREADS': '1'}
    sidecar = tmp_path / 'sidecar'
    def run(command, success=True):
        proc = subprocess.run([sys.executable, '-m', *command], cwd=code, env=env, capture_output=True, text=True, timeout=60)
        assert (proc.returncode == 0) == success, proc.stderr
        return proc
    run(['src.token_sidecar_runner', '--export', str(export), '--model-root', str(model), '--output', str(sidecar), '--device', 'cpu'])
    info = mapper_sweep.read_json(sidecar / 'manifest.json')
    assert info['encoder_dtype'] == 'torch.float16' and info['metadata']['model_files_sha256']
    plan = tmp_path / 'plan.json'
    run(['src.token_stage_a_plan', '--export', str(export), '--sidecar', str(sidecar), '--output', str(plan),
         '--width', '4', '--heads', '2', '--batch-size', '2', '--epochs', '1', '--seed', '7',
         '--eval-seed', '8', '--wall-seconds', '60'])
    assert [t['model'].get('routing_blocks', 0) for t in mapper_sweep.read_json(plan)['trials']] == [0, 1, 2]
    for i in range(3):
        trial_bundle = tmp_path / f'bundle{i}'
        builder.build(trial_bundle, kind='trial', matrix_path=config, trial=i, **kwargs)
        nb = json.loads((trial_bundle / 'token_trial.ipynb').read_text())
        trial_ns = {}
        exec(''.join(nb['cells'][1]['source']), trial_ns)
        for name, item in trial_ns['FILES'].items():
            raw = base64.b64decode(item['data'], validate=True)
            assert hashlib.sha256(raw).hexdigest() == item['sha256']
            path = code / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(raw)
        assert "'--sidecar', AUXILIARY_MOUNT" in ''.join(nb['cells'][2]['source'])
        metadata = json.loads((trial_bundle / 'kernel-metadata.json').read_text())
        assert not metadata['enable_internet'] and metadata['dataset_sources'] == ['user/export', 'user/auxiliary']
        run(['src.token_routing', '--data', str(export), '--sidecar', str(sidecar), '--mode', 'real',
             '--config', str(code / 'matrix.json'), '--trial', str(i), '--output', str(tmp_path / f'run{i}'), '--device', 'cpu'])
        cfg = mapper_sweep.read_json(tmp_path / f'run{i}' / 'config.json')
        assert 'validation latent MSE' in cfg['selection'] and cfg['trial']['training']['seed'] == 7
        assert cfg['provenance']['token_sidecar_sha256'] == mapper_sweep.digest(sidecar / 'manifest.json')
        assert mapper_sweep.read_json(tmp_path / f'run{i}' / 'metrics.json')['status'] == 'complete'
    fail = run(['src.token_sidecar_runner', '--export', str(export), '--model-root', str(model),
                '--output', str(tmp_path / 'too-big'), '--device', 'cpu', '--max-sidecar-bytes', '1'], success=False)
    assert 'exceeds byte limit' in fail.stderr and not (tmp_path / 'too-big').exists()
    # Wrong teacher pooled states must fail without publishing a partial sidecar.
    manifest = mapper_sweep.read_json(export / 'manifest.json')
    path = export / 'validation.safetensors'
    from safetensors.torch import load_file
    tensors = load_file(str(path))
    tensors['prompt_embedding'] *= 2
    save_file(tensors, str(path))
    manifest['files']['validation'] = mapper_sweep.digest(path)
    mapper_sweep.write_json(export / 'manifest.json', manifest)
    fail = run(['src.token_sidecar_runner', '--export', str(export), '--model-root', str(model),
                '--output', str(tmp_path / 'mismatch'), '--device', 'cpu'], success=False)
    assert 'pooled embeddings do not match' in fail.stderr and not (tmp_path / 'mismatch').exists()
    with pytest.raises(ValueError, match='provenance mismatch'):
        token_routing.load_sidecar(export, sidecar, mode='real')


def test_builder_rejects_unmatched_or_excessive_configuration(tmp_path):
    matrix = token_routing.stage_a_matrix({'kind': 'm1', 'channels': 2, 'text_dim': 3, 'width': 4},
             {'batch_size': 2, 'seed': 1}, epochs=1, eval_seed=2, sample_steps=1,
             wall_seconds_cap=60, token_dim=6, heads=2)
    matrix = json.loads(json.dumps(matrix))  # Break in-memory aliases as on disk.
    matrix['trials'][1]['training']['seed'] = 9
    with pytest.raises(ValueError, match='seeds and training budgets'):
        builder.validate_matrix(matrix, 120)
    matrix['trials'][1]['training']['seed'] = 1
    matrix['trials'][2]['model']['latent_dim'] = 55
    with pytest.raises(ValueError, match='backbone'):
        builder.validate_matrix(matrix, 120)
    with pytest.raises(ValueError, match='mount'):
        builder.build(tmp_path / 'bad', kind='sidecar', owner='user', run_tag='run', export_source='u/d',
                      export_mount='/tmp/export', auxiliary_source='u/m', auxiliary_mount='/kaggle/input/model')
