"""CPU-only synthetic pipeline checks; no real image or scientific result."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from src import heldout_images as heldout, mapper_sweep, export_teacher_mapper, real_teacher_dataset as teacher
from src.production_mappers import MapperConfig, create_mapper
from src.reno_teacher import REWARD_WEIGHTS, run_trajectory


def digest(data):
    return hashlib.sha256(data).hexdigest()


def fixture(tmp_path, *, split_provenance=False):
    rows = [{'id': 'a', 'text': 'red cube', 'split': 'train', 'category': 'color', 'group_id': 'a', 'noise_seeds': ['1']},
            {'id': 'b', 'text': 'blue ball', 'split': 'validation', 'category': 'color', 'group_id': 'b', 'noise_seeds': ['2']},
            {'id': 'c', 'text': 'green cone', 'split': 'test', 'category': 'color', 'group_id': 'c', 'noise_seeds': ['3']}]
    manifest = {'schema': 'fixture', 'prompts': rows, 'source': {'revision': 'fixture'}}
    raw = json.dumps(manifest).encode()
    prov = {'manifest_raw_sha256': digest(raw), 'model_revisions': {'sd_turbo': 'fixture'},
            'settings': {'embedding': 'SD-Turbo CLIPTextModel pooler_output, max_length padding/truncation',
                         'initial_noise': 'CPU torch.randn float32 seeded by manifest uint64; cast CUDA float16',
                         'steps': 1, 'guidance_scale': 0.0, 'resolution': 512, 'pipeline_seed': 2718,
                         'points': 50, 'updates': 49}}
    if split_provenance:
        prov.update(model_hashes={'sd_turbo': {'weights': 'model-hash'}},
                    source_sha256={'teacher.py': 'code-hash'},
                    input_configuration={'revision': 'fixture'}, environment={'torch': 'fixture'})
        prov['settings']['splits'] = ['train', 'validation']
    root = tmp_path / 'dataset'
    (root / 'records').mkdir(parents=True)
    (root / 'manifest.json').write_bytes(raw)
    (root / 'provenance.json').write_text(json.dumps(prov))
    rewards = {name: (lambda x, prompt: (x ** 2).mean()) for name, _ in REWARD_WEIGHTS}
    for row in rows:
        seed = row['noise_seeds'][0]
        z = torch.randn((1, 4, 64, 64), generator=torch.Generator().manual_seed(int(seed))).half()
        result = run_trajectory(z, row['text'], lambda x, prompt: x * .1, lambda x: x, rewards)
        teacher.create_record(root / 'records', manifest, (row['id'], seed), result, torch.ones(1, 2), prov)
    export = tmp_path / 'export'
    export_teacher_mapper.export(root, export)
    if split_provenance:
        test_prov = json.loads(json.dumps(prov))
        test_prov['settings']['splits'] = ['test']
        (root / 'provenance.json').write_text(json.dumps(test_prov))
        row = rows[-1]
        seed = row['noise_seeds'][0]
        z = torch.randn((1, 4, 64, 64), generator=torch.Generator().manual_seed(int(seed))).half()
        result = run_trajectory(z, row['text'], lambda x, prompt: x * .1, lambda x: x, rewards)
        (root / 'records' / teacher.key_name((row['id'], seed))).unlink()
        teacher.create_record(root / 'records', manifest, (row['id'], seed), result, torch.ones(1, 2), test_prov)
    return root, export, manifest


class ToyPipe:
    def __init__(self):
        self.calls = []

    def apply(self, **kwargs):
        self.calls.append(kwargs)
        assert kwargs['generator'].initial_seed() == 2718
        assert kwargs['num_inference_steps'] == 1 and kwargs['guidance_scale'] == 0
        # Synthetic images only, no research claim.
        return torch.sigmoid(kwargs['latents'][:, :3, :1, :1].float()).expand(1, 3, 512, 512)


def models():
    return {kind: create_mapper(MapperConfig(kind=kind, channels=4, text_dim=2, width=4,
                                             latent_dim=2, diffusion_steps=8), seed=9).eval()
            for kind in ('m1', 'm2', 'm3')}


@pytest.fixture(autouse=True)
def threads():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


def test_matched_generation_and_vqa_staging(tmp_path, monkeypatch):
    root, export, _ = fixture(tmp_path)
    _, prov = mapper_sweep.load_real_export(export)
    _, _, records = heldout.test_records(root, prov)
    pipe = ToyPipe()
    result = heldout.generate(records, models(), pipe, tmp_path / 'images', mapper_seed=1234, device=torch.device('cpu'))
    assert [r['method'] for r in result] == list(heldout.METHODS)
    journal = [json.loads(line) for line in (tmp_path / 'images/completed-images.jsonl').read_text().splitlines()]
    assert journal == result
    assert len({r['mapper_seed'] for r in result if r['method'].startswith('m3_')}) == 1
    assert all(r['seed'] == '3' and r['prompt_id'] == 'c' for r in result)
    for r, call in zip(result, pipe.calls):
        saved = np.load(r['output']['path'], allow_pickle=False)
        assert np.array_equal(saved, call['latents'][0].float().numpy())
        assert digest(Path(r['image_path']).read_bytes()) == r['image_sha256']
    assert np.array_equal(np.load(result[0]['initial']['path']), np.load(result[0]['output']['path']))
    assert np.array_equal(np.load(result[1]['teacher']['path']), np.load(result[1]['output']['path']))
    monkeypatch.setattr(heldout.vqa, 'verify_source', lambda source: {'synthetic': True})
    runs = heldout.stage_vqa(result, tmp_path / 'vqa', tmp_path)
    assert len(runs) == 8
    assert all(len(json.loads((Path(p) / 'adapter_manifest.json').read_text())['records']) == 1 for p in runs)
    with pytest.raises(FileExistsError):
        heldout.generate(records, models(), pipe, tmp_path / 'images', mapper_seed=1234, device=torch.device('cpu'))


def test_generation_failure_retains_completed_journal(tmp_path):
    root, export, _ = fixture(tmp_path)
    _, prov = mapper_sweep.load_real_export(export)
    _, _, records = heldout.test_records(root, prov)
    class FailingPipe(ToyPipe):
        def apply(self, **kwargs):
            if self.calls:
                raise RuntimeError('synthetic interruption')
            return super().apply(**kwargs)
    with pytest.raises(RuntimeError, match='synthetic interruption'):
        heldout.generate(records, models(), FailingPipe(), tmp_path / 'partial',
                         mapper_seed=1234, device=torch.device('cpu'))
    rows = [json.loads(line) for line in (tmp_path / 'partial/completed-images.jsonl').read_text().splitlines()]
    assert len(rows) == 1 and rows[0]['method'] == 'random'
    assert digest(Path(rows[0]['image_path']).read_bytes()) == rows[0]['image_sha256']


def test_resume_interrupted_generation_in_fresh_directory(tmp_path):
    root, export, _ = fixture(tmp_path)
    _, prov = mapper_sweep.load_real_export(export)
    _, _, records = heldout.test_records(root, prov)
    context = {'mapper_seed': 1234, 'manifest_sha256': digest((root / 'manifest.json').read_bytes()),
               'config': 'synthetic', 'model_sha256': 'synthetic'}
    class Interrupted(ToyPipe):
        def apply(self, **kwargs):
            if len(self.calls) == 3:
                raise RuntimeError('synthetic interruption')
            return super().apply(**kwargs)
    with pytest.raises(RuntimeError, match='interruption'):
        heldout.generate(records, models(), Interrupted(), tmp_path / 'prior', mapper_seed=1234,
                         device=torch.device('cpu'), resume_context=context)
    (tmp_path / 'prior/checkpoints/.pending-interrupted').write_bytes(b'incomplete')
    pipe = ToyPipe()
    resumed = heldout.generate(records, models(), pipe, tmp_path / 'resumed', mapper_seed=1234,
                               device=torch.device('cpu'), resume_context=context, resume_from=tmp_path / 'prior')
    assert len(pipe.calls) == 5
    assert [r['method'] for r in resumed] == list(heldout.METHODS)
    assert len(list((tmp_path / 'resumed' / 'checkpoints').glob('*.json'))) == 8
    assert len({(r['prompt_id'], r['seed'], r['method']) for r in resumed}) == 8
    assert len(list((tmp_path / 'prior' / 'checkpoints').glob('*.json'))) == 3
    clean = heldout.generate(records, models(), ToyPipe(), tmp_path / 'clean', mapper_seed=1234,
                             device=torch.device('cpu'), resume_context=context)
    assert [r['image_sha256'] for r in resumed] == [r['image_sha256'] for r in clean]
    assert [r['output']['sha256'] for r in resumed] == [r['output']['sha256'] for r in clean]
    again = ToyPipe()
    rerun = heldout.generate(records, models(), again, tmp_path / 'again', mapper_seed=1234,
                             device=torch.device('cpu'), resume_context=context, resume_from=tmp_path / 'resumed')
    assert not again.calls and len(rerun) == 8


def test_resume_context_and_duplicate_pair_rejected(tmp_path):
    root, export, _ = fixture(tmp_path)
    _, prov = mapper_sweep.load_real_export(export)
    _, _, records = heldout.test_records(root, prov)
    prior = tmp_path / 'prior'
    context = {'mapper_seed': 1234, 'manifest': 'fixture', 'model': 'one', 'config': 'one'}
    heldout.generate(records, models(), ToyPipe(), prior, mapper_seed=1234,
                     device=torch.device('cpu'), resume_context=context)
    for field in ('manifest', 'model', 'config'):
        changed = dict(context, **{field: 'different'})
        pipe = ToyPipe()
        with pytest.raises(ValueError, match='identity mismatch'):
            heldout.generate(records, models(), pipe, tmp_path / field, mapper_seed=1234,
                             device=torch.device('cpu'), resume_context=changed, resume_from=prior)
        assert not pipe.calls
    altered = [(key, row, tensors, trajectory, '0' * 64) for key, row, tensors, trajectory, _ in records]
    with pytest.raises(ValueError, match='pair identity mismatch'):
        heldout.generate(altered, models(), ToyPipe(), tmp_path / 'altered', mapper_seed=1234,
                         device=torch.device('cpu'), resume_context=context, resume_from=prior)
    with pytest.raises(ValueError, match='duplicate generation pair'):
        heldout.generate(records * 2, models(), ToyPipe(), tmp_path / 'duplicate', mapper_seed=1234,
                         device=torch.device('cpu'), resume_context=context, resume_from=prior)


@pytest.mark.parametrize('corruption', ['identity', 'record', 'image', 'latent', 'missing', 'duplicate', 'symlink'])
def test_resume_rejects_corruption_before_any_generation(tmp_path, corruption):
    root, export, _ = fixture(tmp_path)
    _, prov = mapper_sweep.load_real_export(export)
    _, _, records = heldout.test_records(root, prov)
    context = {'mapper_seed': 1234, 'config': 'synthetic', 'model_sha256': 'synthetic'}
    prior = tmp_path / 'prior'
    heldout.generate(records, models(), ToyPipe(), prior, mapper_seed=1234,
                     device=torch.device('cpu'), resume_context=context)
    checkpoints = sorted((prior / 'checkpoints').glob('*.json'))
    checkpoint = checkpoints[0]
    row = json.loads(checkpoint.read_text())
    if corruption == 'identity':
        (prior / 'resume-identity.json').write_text('{}')
    elif corruption == 'record':
        row['teacher_record_sha256'] = '0' * 64
        checkpoint.write_text(json.dumps(row))
    elif corruption == 'image':
        (prior / row['image_path']).write_bytes(b'bad')
    elif corruption == 'latent':
        (prior / row['output']['path']).write_bytes(b'bad')
    elif corruption == 'missing':
        (prior / row['initial']['path']).unlink()
    elif corruption == 'duplicate':
        checkpoint.with_name(checkpoint.stem + '--duplicate.json').write_bytes(checkpoint.read_bytes())
    elif corruption == 'symlink':
        (prior / 'link').symlink_to(checkpoint)
    pipe = ToyPipe()
    with pytest.raises((ValueError, OSError)):
        heldout.generate(records, models(), pipe, tmp_path / 'resume', mapper_seed=1234,
                         device=torch.device('cpu'), resume_context=context, resume_from=prior)
    assert not pipe.calls and not (tmp_path / 'resume').exists()


def test_reject_mismatch_or_missing(tmp_path):
    root, export, manifest = fixture(tmp_path)
    _, prov = mapper_sweep.load_real_export(export)
    bad = json.loads(json.dumps(prov))
    bad['declared_provenance']['source']['manifest_sha256'] = 'wrong'
    with pytest.raises(ValueError, match='provenance differ'):
        heldout.test_records(root, bad)
    path = root / 'records' / teacher.key_name(('c', '3'))
    path.unlink()
    with pytest.raises(ValueError, match='missing or unsafe'):
        heldout.test_records(root, prov)
    with pytest.raises(PermissionError, match='release'):
        heldout.run(None, None, None, None, None, release_test=False, mapper_seed=1)


def test_split_provenance_preserves_record_identity(tmp_path):
    root, export, _ = fixture(tmp_path, split_provenance=True)
    _, exported = mapper_sweep.load_real_export(export)
    train = exported['declared_provenance']['teacher']['teacher_provenance']
    test = json.loads((root / 'provenance.json').read_text())
    train_before, test_before = json.dumps(train, sort_keys=True), json.dumps(test, sort_keys=True)
    evidence = heldout.compare_teacher_provenance(train, test)
    assert evidence == {'comparison': 'train-validation-to-test',
                        'training_provenance_sha256': digest(teacher.canonical(train)),
                        'test_provenance_sha256': digest(teacher.canonical(test)),
                        'hash_encoding': 'canonical JSON (sorted keys, compact UTF-8)'}
    assert evidence['training_provenance_sha256'] != evidence['test_provenance_sha256']
    assert (json.dumps(train, sort_keys=True), json.dumps(test, sort_keys=True)) == (train_before, test_before)
    _, returned, records = heldout.test_records(root, exported)
    assert returned == test and len(records) == 1
    # A compatible outer provenance cannot legitimize records bound to training provenance.
    path = root / 'records' / teacher.key_name(('c', '3'))
    envelope = json.loads(path.read_bytes())
    envelope['payload']['provenance'] = train
    envelope['sha256'] = digest(teacher.canonical(envelope['payload']))
    path.write_bytes(teacher.canonical(envelope))
    with pytest.raises(ValueError, match='record, manifest or provenance mismatch'):
        heldout.test_records(root, exported)


@pytest.mark.parametrize('section,key,value', [
    ('model_revisions', 'sd_turbo', 'different-model'),
    ('model_hashes', 'sd_turbo', {'weights': 'different-hash'}),
    ('settings', 'pipeline_seed', 999),
    ('settings', 'pipeline_seed', True),
    ('settings', 'shard_count', 2),
    ('source_sha256', 'teacher.py', 'different-code'),
    ('input_configuration', 'revision', 'different-input'),
    ('environment', 'torch', 'different-version'),
    ('settings', 'unexpected', 'extra-setting'),
])
def test_split_provenance_rejects_changes(tmp_path, section, key, value):
    root, export, _ = fixture(tmp_path, split_provenance=True)
    _, exported = mapper_sweep.load_real_export(export)
    test = json.loads((root / 'provenance.json').read_text())
    test[section][key] = value
    (root / 'provenance.json').write_text(json.dumps(test))
    with pytest.raises(ValueError, match='provenance differ'):
        heldout.test_records(root, exported)


@pytest.mark.parametrize('train_splits,test_splits', [
    (['train'], ['test']), (['train', 'validation'], ['validation', 'test']),
    (['train', 'validation'], ['test', 'test']), (['train', 'validation'], []),
    (['train', 'validation'], ['unknown']), (['train', 'validation'], None),
    (['train', 'validation', 'test'], ['test']), (['test'], ['test']),
])
def test_reject_unexpected_split_declarations(train_splits, test_splits):
    train = {'settings': {'splits': train_splits}, 'model': 'same'}
    test = {'settings': {'splits': test_splits}, 'model': 'same'}
    with pytest.raises(ValueError, match='provenance differ'):
        heldout.compare_teacher_provenance(train, test)


def test_reject_manifest_and_record_tampering(tmp_path):
    root, export, _ = fixture(tmp_path, split_provenance=True)
    _, exported = mapper_sweep.load_real_export(export)
    raw = (root / 'manifest.json').read_bytes()
    (root / 'manifest.json').write_bytes(raw + b' ')
    with pytest.raises(ValueError, match='manifest mismatch'):
        heldout.test_records(root, exported)
    test = json.loads((root / 'provenance.json').read_text())
    test['manifest_raw_sha256'] = digest(raw + b' ')
    (root / 'provenance.json').write_text(json.dumps(test))
    with pytest.raises(ValueError, match='provenance differ: manifest'):
        heldout.test_records(root, exported)
    (root / 'manifest.json').write_bytes(raw)
    test['manifest_raw_sha256'] = digest(raw)
    (root / 'provenance.json').write_text(json.dumps(test))
    path = root / 'records' / teacher.key_name(('c', '3'))
    envelope = json.loads(path.read_bytes())
    envelope['payload']['tensors_sha256'] = '0' * 64
    envelope['sha256'] = digest(teacher.canonical(envelope['payload']))
    path.write_bytes(teacher.canonical(envelope))
    with pytest.raises(ValueError, match='tensor checksum mismatch'):
        heldout.test_records(root, exported)


def test_identical_provenance_and_missing_splits():
    train = {'settings': {'splits': ['train', 'validation', 'test']}, 'model': 'same'}
    assert heldout.compare_teacher_provenance(train, train)['comparison'] == 'identical'
    legacy = {'settings': {}, 'model': 'same'}
    assert heldout.compare_teacher_provenance(legacy, legacy)['comparison'] == 'identical'
    with pytest.raises(ValueError, match='provenance differ'):
        heldout.compare_teacher_provenance(legacy, {'settings': {'splits': ['test']}, 'model': 'same'})


def test_selected_checkpoint_integrity(tmp_path):
    root, export, _ = fixture(tmp_path, split_provenance=True)
    data, prov = mapper_sweep.load_real_export(export)
    selected = {}
    for kind in ('m1', 'm2', 'm3'):
        trial = {'model': {'kind': kind, 'channels': 4, 'text_dim': 2, 'width': 4, 'latent_dim': 2, 'diffusion_steps': 8},
                 'training': {'batch_size': 1, 'seed': 42}, 'epochs': 1, 'eval_seed': 7,
                 'sample_steps': 4, 'wall_seconds_cap': 60}
        run = tmp_path / kind
        mapper_sweep.run_trial({'schema': 'mapper-sweep-v1', 'trials': [trial]}, 0, data, prov, run)
        selected[kind] = {'run': str(run), 'checkpoint_sha256': mapper_sweep.digest(run / 'best.pt')}
    loaded, evidence, selected_prov = heldout.load_selected(export, selected, device='cpu')
    assert set(loaded) == set(evidence) == {'m1', 'm2', 'm3'}
    assert len(heldout.test_records(root, selected_prov)[2]) == 1
    selected['m1']['checkpoint_sha256'] = '0' * 64
    with pytest.raises(ValueError, match='checkpoint hash'):
        heldout.load_selected(export, selected, device='cpu')
