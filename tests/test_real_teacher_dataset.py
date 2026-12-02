import base64
import copy
import json
import os
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch

from src import real_teacher_dataset as real
from src import build_real_teacher_kaggle as builder
from src.reno_teacher import run_trajectory, REWARD_WEIGHTS


@pytest.fixture
def manifest():
    return {'prompts': [
        {'id': 'a', 'text': 'red cube', 'split': 'train', 'group_id': '1', 'noise_seeds': ['1', '2']},
        {'id': 'b', 'text': 'blue sphere', 'split': 'validation', 'group_id': '2', 'noise_seeds': ['3']},
        {'id': 'c', 'text': 'green cone', 'split': 'test', 'group_id': '3', 'noise_seeds': ['4']}]}


@pytest.fixture
def result():
    z = torch.ones(1, 2, 2, 2)
    generate = lambda x, prompt: x * 0.1
    preprocess = lambda x: x
    rewards = {name: (lambda x, prompt: (x ** 2).mean()) for name, _ in REWARD_WEIGHTS}
    return run_trajectory(z, 'red cube', generate, preprocess, rewards)


def write(root, manifest, key, result, provenance=None, embedding=None):
    real.create_record(root, manifest, key, result, torch.ones(1, 3) if embedding is None else embedding,
                       provenance or {'model': 'fixture'})


def test_trajectory_roundtrip_resume_and_split(tmp_path, manifest, result):
    assert len(result.trace) == 50 and result.updates == 49
    write(tmp_path, manifest, ('a', '1'), result)
    tensors, info = real.read_record(tmp_path / real.key_name(('a', '1')), manifest, ('a', '1'), {'model': 'fixture'})
    assert torch.equal(tensors['optimized_latent'], result.best_latent)
    assert info['best_index'] == min(range(50), key=lambda i: info['trace'][i]['weighted_reward_loss'])
    present, missing = real.inspect_records(tmp_path, manifest, {'model': 'fixture'}, ('train', 'validation'))
    assert present == [('a', '1')] and missing == [('a', '2'), ('b', '3')]
    with pytest.raises(FileExistsError):
        write(tmp_path, manifest, ('a', '1'), result)
    with pytest.raises(ValueError, match='missing'):
        real.load_mapper_tensors(tmp_path, manifest, {'model': 'fixture'}, split='train')
    write(tmp_path, manifest, ('a', '2'), result)
    (z, text, target), keys = real.load_mapper_tensors(tmp_path, manifest, {'model': 'fixture'}, split='train')
    assert keys == [('a', '1'), ('a', '2')] and z.shape == (2, 2, 2, 2) and text.shape == (2, 3)
    assert torch.equal(target[0], result.best_latent[0])
    write(tmp_path, manifest, ('c', '4'), result)
    with pytest.raises(ValueError, match='unexpected'):
        real.inspect_records(tmp_path, manifest, {'model': 'fixture'}, ('train', 'validation'))


def test_manifest_provenance_tampering_and_best(tmp_path, manifest, result):
    write(tmp_path, manifest, ('a', '1'), result)
    path = tmp_path / real.key_name(('a', '1'))
    changed = copy.deepcopy(manifest)
    changed['prompts'][0]['split'] = 'test'
    with pytest.raises(ValueError, match='mismatch'):
        real.read_record(path, changed, ('a', '1'), {'model': 'fixture'})
    with pytest.raises(ValueError, match='mismatch'):
        real.read_record(path, manifest, ('a', '1'), {'model': 'other'})
    obj = json.loads(path.read_bytes())
    obj['payload']['teacher']['best_index'] = (result.best_index + 1) % 50
    obj['sha256'] = real.digest(real.canonical(obj['payload']))
    path.write_bytes(real.canonical(obj))
    with pytest.raises(ValueError, match='best'):
        real.read_record(path, manifest, ('a', '1'), {'model': 'fixture'})


def test_embeddings_consistent_and_atomic_failure(tmp_path, manifest, result, monkeypatch):
    write(tmp_path, manifest, ('a', '1'), result)
    write(tmp_path, manifest, ('a', '2'), result, embedding=torch.zeros(1, 3))
    with pytest.raises(ValueError, match='embeddings'):
        real.inspect_records(tmp_path, manifest, {'model': 'fixture'}, ('train',))
    def fail(*args, **kwargs):
        raise OSError('interrupted')
    monkeypatch.setattr(real.os, 'link', fail)
    with pytest.raises(OSError):
        write(tmp_path, manifest, ('b', '3'), result)
    assert not (tmp_path / real.key_name(('b', '3'))).exists()
    assert not list(tmp_path.glob('.tmp-*'))


def test_embedding_uses_pooler_and_mask():
    class Tokenizer:
        model_max_length = 3
        def __call__(self, prompt, **kwargs):
            assert kwargs['padding'] == 'max_length' and kwargs['truncation']
            return SimpleNamespace(input_ids=torch.tensor([[1, 2, 0]]), attention_mask=torch.tensor([[1, 1, 0]]))
    class Encoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.p = torch.nn.Parameter(torch.tensor(1.))
            self.config = SimpleNamespace(use_attention_mask=True)
        def forward(self, input_ids, attention_mask):
            assert attention_mask.tolist() == [[1, 1, 0]]
            return SimpleNamespace(pooler_output=input_ids.float())
    output = real.prompt_embedding(SimpleNamespace(tokenizer=Tokenizer(), text_encoder=Encoder()), 'text')
    assert output.tolist() == [[1., 2., 0.]] and not output.requires_grad


def test_builder_embeds_exact_inputs_and_test_excluded(tmp_path, manifest):
    m = tmp_path / 'manifest.json'; m.write_text(json.dumps(manifest))
    p = tmp_path / 'plan.json'; p.write_text('{}')
    hashes = builder.build(tmp_path / 'notebook', m, p)
    notebook = json.loads((tmp_path / 'notebook/real_teacher.ipynb').read_text())
    assert hashes['manifest.json'] == real.digest(m.read_bytes())
    assert hashes['teacher_timing.py'] == real.digest((builder.ROOT / 'src/teacher_timing.py').read_bytes())
    embedded = ''.join(notebook['cells'][1]['source'])
    assert 'CAPTURE_TIMING = True' in embedded
    assert "SPLITS = ['train', 'validation']" in embedded
    run = ''.join(notebook['cells'][2]['source'])
    assert 'timeout=remaining + 60' in run and 'finally:' in run
    assert "cmd.append('--capture-timing')" in run
    namespace = {}
    exec(embedded, namespace)
    code = tmp_path / 'flat'
    code.mkdir()
    for name, item in namespace['FILES'].items():
        (code / name).write_bytes(base64.b64decode(item['data'], validate=True))
    proc = subprocess.run([sys.executable, '-c', 'import teacher_timing, real_teacher_dataset, reno_kaggle_diagnostic'],
                          cwd=code, env={**os.environ, 'PYTHONPATH': str(code)}, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr


def test_shards_partition_merge_and_restore(tmp_path, manifest, result, monkeypatch):
    monkeypatch.setattr(real, 'validate_full_source_manifest', lambda *args: None)
    splits = ('train', 'validation')
    count = 3
    keys = [real.shard_keys(manifest, splits, i, count) for i in range(count)]
    assert real.validate_partition(manifest, splits, count) == 3
    assert sum(map(len, keys)) == len(set().union(*keys)) == 3
    m = tmp_path / 'manifest.json'; m.write_text(json.dumps(manifest))
    raw = m.read_bytes()
    provenance = {'manifest_raw_sha256': real.digest(raw), 'settings': {'splits': list(splits), 'shard_count': count}}
    roots = []
    for i in range(count):
        root = tmp_path / f'shard-{i}'
        (root / 'records').mkdir(parents=True)
        (root / 'manifest.json').write_bytes(raw)
        real.atomic_json(root / 'provenance.json', provenance)
        real.atomic_json(root / 'shard.json', {'schema': 'reno-shard-v1', 'shard_index': i, 'shard_count': count,
                                              'splits': list(splits), 'provenance_sha256': real.digest(real.canonical(provenance))})
        for key in keys[i]:
            write(root / 'records', manifest, key, result, provenance)
        roots.append(root)
    restored = tmp_path / 'restore'
    assert real.restore_shard(roots[0], restored, m, shard_index=0, shard_count=count, splits=splits) == len(keys[0])
    assert real.restore_shard(roots[0], restored, m, shard_index=0, shard_count=count, splits=splits) == len(keys[0])
    with pytest.raises(ValueError, match='identity'):
        real.restore_shard(roots[0], tmp_path / 'wrong', m, shard_index=1, shard_count=count, splits=splits)
    with pytest.raises(ValueError, match='missing shard'):
        real.merge_shards(roots[:-1], m, tmp_path, tmp_path / 'merged')
    merged = tmp_path / 'merged'
    index = real.merge_shards(roots, m, tmp_path, merged)
    assert len(index['files']) == 3
    assert real.merge_shards(roots, m, tmp_path, merged) == index
    data, ordered = real.load_mapper_tensors(merged / 'records', manifest, provenance, split='train')
    assert len(ordered) == len(data[0]) == 2
    key = next(iter(set().union(*keys)))
    target = merged / 'records' / real.key_name(key)
    target.write_bytes(target.read_bytes() + b'corrupt')
    with pytest.raises(ValueError, match='differs'):
        real.merge_shards(roots, m, tmp_path, merged)


def test_shard_incomplete_and_tamper_rejected(tmp_path, manifest, result, monkeypatch):
    monkeypatch.setattr(real, 'validate_full_source_manifest', lambda *args: None)
    m = tmp_path / 'm.json'; m.write_text(json.dumps(manifest))
    root = tmp_path / 'shard'; (root / 'records').mkdir(parents=True)
    p = {'manifest_raw_sha256': real.digest(m.read_bytes()), 'settings': {'splits': ['train'], 'shard_count': 1}}
    (root / 'manifest.json').write_bytes(m.read_bytes())
    real.atomic_json(root / 'provenance.json', p)
    real.atomic_json(root / 'shard.json', {'schema': 'reno-shard-v1', 'shard_index': 0, 'shard_count': 1,
                                          'splits': ['train'], 'provenance_sha256': real.digest(real.canonical(p))})
    write(root / 'records', manifest, ('a', '1'), result, p)
    with pytest.raises(ValueError, match='incomplete'):
        real.merge_shards([root], m, tmp_path, tmp_path / 'merged')
    path = root / 'records' / real.key_name(('a', '1'))
    path.write_bytes(path.read_bytes() + b' ')
    with pytest.raises(ValueError, match='envelope'):
        real.restore_shard(root, tmp_path / 'restored', m, shard_index=0, shard_count=1, splits=('train',))


@pytest.mark.parametrize('value', [0, -1, float('nan'), float('inf')])
def test_builder_rejects_invalid_wall_time(tmp_path, manifest, value):
    m = tmp_path / 'm'; m.write_text(json.dumps(manifest))
    p = tmp_path / 'p'; p.write_text('{}')
    with pytest.raises(ValueError, match='wall_seconds'):
        builder.build(tmp_path / 'output', m, p, wall_seconds=value)


def test_builder_attachment_and_unique_shards(tmp_path, manifest):
    m = tmp_path / 'm'; m.write_text(json.dumps(manifest))
    p = tmp_path / 'p'; p.write_text('{}')
    for i in range(2):
        dest = tmp_path / f'nb{i}'
        builder.build(dest, m, p, shard_index=i, shard_count=2, kernel_owner='owner',
                      resume_mount='/kaggle/input/prior/teacher-shard/dataset', dataset_sources=['owner/prior'])
        metadata = json.loads((dest / 'kernel-metadata.json').read_text())
        assert metadata['id'] == f'owner/reno-teacher-run1-{i}-of-2'
        assert metadata['dataset_sources'] == ['owner/prior']
        notebook = json.loads((dest / 'real_teacher.ipynb').read_text())
        assert f'SHARD_INDEX = {i}' in ''.join(notebook['cells'][1]['source'])
        assert 'restore_shard(RESUME_MOUNT' in ''.join(notebook['cells'][2]['source'])
    with pytest.raises(ValueError, match='attachment'):
        builder.build(tmp_path / 'bad', m, p, dataset_sources=['owner/prior'])


def test_cpu_trajectory_interruption_restarts_from_initial_noise():
    z = torch.ones(1, 2, 2, 2)
    generate = lambda x, prompt: x * 0.1
    preprocess = lambda x: x
    rewards = {name: (lambda x, prompt: (x ** 2).mean()) for name, _ in REWARD_WEIGHTS}
    snapshots = []
    def interrupt(snapshot):
        snapshots.append(snapshot)
        if snapshot['row']['index'] == 25:
            raise real.CooperativeDeadline('synthetic deadline')
    with pytest.raises(real.CooperativeDeadline):
        run_trajectory(z, 'red cube', generate, preprocess, rewards, on_point=interrupt)
    assert len(snapshots) == 26 and snapshots[-1]['updates'] == 26
    restarted = run_trajectory(z, 'red cube', generate, preprocess, rewards)
    uninterrupted = run_trajectory(z, 'red cube', generate, preprocess, rewards)
    assert restarted.trace == uninterrupted.trace
    assert torch.equal(restarted.best_latent, uninterrupted.best_latent)
    assert torch.equal(z, torch.ones_like(z))


def test_cpu_cooperative_interruption_and_resume(tmp_path, manifest, result, monkeypatch):
    import types

    m = tmp_path / 'manifest.json'; m.write_text(json.dumps(manifest))
    config = tmp_path / 'inputs.json'
    config.write_text(json.dumps({'revisions': {}, 'hashes': {}, 'checkout': '', 'roots': {}}))
    out = tmp_path / 'output'
    now = [0.0]
    monkeypatch.setattr(real.time, 'monotonic', lambda: now[0])
    monkeypatch.setattr(real, 'validate_full_source_manifest', lambda *args: None)
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)
    monkeypatch.setattr(torch.cuda, 'max_memory_allocated', lambda: 0)
    monkeypatch.setattr(torch.cuda, 'max_memory_reserved', lambda: 0)
    monkeypatch.setattr(real, 'environment', lambda: {
        'python': 'test', 'platform': 'cpu', 'packages': {}, 'torch_cuda': None,
        'gpu_name': 'synthetic', 'vram_bytes': 0})
    monkeypatch.setattr(real, 'prompt_embedding', lambda *args: torch.ones(1, 3))
    original_to = torch.Tensor.to
    def cpu_to(tensor, *args, **kwargs):
        if args and args[0] == 'cuda':
            return original_to(tensor, dtype=kwargs.get('dtype', tensor.dtype))
        return original_to(tensor, *args, **kwargs)
    monkeypatch.setattr(torch.Tensor, 'to', cpu_to)
    loader = types.ModuleType('src.reno_kaggle_diagnostic')
    loader.load_objects = lambda *args: (object(), None, None, None)
    monkeypatch.setitem(sys.modules, loader.__name__, loader)
    calls = []
    def trajectory(z, prompt, generate, preprocess, scores, *, mode, on_point):
        calls.append(prompt)
        if len(calls) == 2:
            now[0] = 20.0
            on_point({'row': result.trace[0], 'updates': 1, 'best_index': 0,
                      'initial_latent': result.initial_latent,
                      'current_latent_after_update': result.initial_latent.clone(),
                      'best_latent': result.best_latent})
        return result
    monkeypatch.setattr(real, 'run_trajectory', trajectory)
    interrupted = real.run(m, tmp_path, config, out, wall_seconds=10)
    assert interrupted['status'] == 'interrupted' and interrupted['reason'] == 'cooperative_deadline'
    assert (interrupted['present'], interrupted['missing'], interrupted['current_point']) == (1, 2, 0)
    saved = {p.name: p.read_bytes() for p in (out / 'records').iterdir()}
    assert len(saved) == 1 and json.loads((out / 'status.json').read_text())['status'] == 'interrupted'
    partial = (out / 'partial.json').read_bytes()
    now[0] = 0.0
    completed = real.run(m, tmp_path, config, out, wall_seconds=10)
    assert completed['status'] == 'complete' and completed['present'] == 3
    assert all((out / 'records' / name).read_bytes() == data for name, data in saved.items())
    assert (out / 'partial.json').read_bytes() == partial
    assert len(calls) == 4  # the incomplete second pair is restarted, not continued


def test_failed_run_preserves_status(tmp_path, manifest, monkeypatch):
    m = tmp_path / 'm.json'; m.write_text(json.dumps(manifest))
    config = tmp_path / 'inputs.json'; config.write_text('{}')
    monkeypatch.setattr(real, 'validate_full_source_manifest', lambda *args: None)
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    with pytest.raises(RuntimeError, match='CUDA'):
        real.run(m, tmp_path, config, tmp_path / 'output')
    status = json.loads((tmp_path / 'output/status.json').read_text())
    assert status['status'] == 'failed' and status['error_type'] == 'RuntimeError'
