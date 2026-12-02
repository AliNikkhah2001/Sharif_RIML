"""Generate matched held-out images from genuine teacher records and selected mappers.

No model is downloaded and no job is submitted. This opens test records only
with an explicit release flag. Checkpoint/record hashes detect modification, not
fabrication, split independence, release authorization or model equivalence.
Teacher optimization latency is NOT contained in the teacher records; the
reported generation times exclude it and must not be used as teacher end-to-end
latency. Output is not directly a main_results records file for that reason.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import re
import shutil
import sys
import time
import tempfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from . import real_teacher_dataset as teacher, mapper_sweep as sweep
from .mapper_sampling import derive_sample_seed, map_individually
from .mapper_training import _fingerprint, load_mapper
from .reno_pilot import verify_upstream_checkout
from .reno_loader_preflight import REQUIRED
from .reno_teacher import SD_TURBO_REVISION
from .stage_reno_inputs import LFS_ANCHORS
from . import t2i_blip_vqa_adapter as vqa

METHODS = ('random', 'teacher', 'm1', 'm2', 'm3_1', 'm3_2', 'm3_4', 'm3_8')
STREAM = 'heldout-inference'


def sha(path):
    return sweep.digest(path)


def verify_sd(root, revisions, hashes):
    """Check exact local inventory and pinned LFS anchors, without trusting symlinks."""
    if revisions.get('sd_turbo') != SD_TURBO_REVISION:
        raise ValueError('incorrect SD-Turbo revision')
    root = Path(root)
    entries = hashes.get('sd_turbo')
    if root.is_symlink() or not root.is_dir() or not isinstance(entries, dict) or not REQUIRED['sd_turbo'].issubset(entries):
        raise ValueError('invalid SD-Turbo inventory')
    files = set()
    for p in root.rglob('*'):
        if p.is_symlink() or not (p.is_file() or p.is_dir()):
            raise ValueError('unsafe SD-Turbo inventory')
        if p.is_file():
            files.add(p.relative_to(root).as_posix())
    if files != set(entries):
        raise ValueError('SD-Turbo inventory coverage mismatch')
    for name in sorted(files):
        if not re.fullmatch(r'[0-9a-f]{64}', str(entries[name])) or sha(root / name) != entries[name]:
            raise ValueError('SD-Turbo inventory hash mismatch')
    for name in ('text_encoder/model.fp16.safetensors', 'unet/diffusion_pytorch_model.fp16.safetensors', 'vae/diffusion_pytorch_model.fp16.safetensors'):
        if entries[name] != LFS_ANCHORS[name]:
            raise ValueError('SD-Turbo anchor mismatch')
    return dict(entries)


def load_selected(export, selected, *, device):
    """Require externally frozen checkpoint hashes and validation-selected epochs."""
    data, provenance = sweep.load_real_export(export)
    models, evidence = {}, {}
    if set(selected) != {'m1', 'm2', 'm3'}:
        raise ValueError('exactly three selected checkpoints required')
    for kind, spec in selected.items():
        if not isinstance(spec, dict) or set(spec) != {'run', 'checkpoint_sha256'}:
            raise ValueError('selected checkpoint must specify run and frozen hash')
        root = Path(spec['run'])
        config, metrics = sweep.read_json(root / 'config.json'), sweep.read_json(root / 'metrics.json')
        trial, model_config, train_config = sweep.trial_spec(config['matrix'], config['trial_index'])
        if model_config.kind != kind or trial != config['trial'] or config['provenance'] != provenance:
            raise ValueError('selected trial or provenance mismatch')
        if model_config.no_prompt or model_config.routing_blocks or (kind == 'm3' and model_config.diffusion_steps < 8):
            raise ValueError('selected model is not the original mapper or lacks required steps')
        if config.get('source_sha256', {}).get('production_mappers.py') != sha(Path(__file__).with_name('production_mappers.py')):
            raise ValueError('mapper implementation differs from training source')
        path = root / 'best.pt'
        before = sha(path)
        if before != spec['checkpoint_sha256'] or before != metrics.get('best_checkpoint_sha256') or metrics.get('status') != 'complete':
            raise ValueError('selected checkpoint hash or trial status mismatch')
        payload = torch.load(path, map_location='cpu', weights_only=True)
        history = metrics.get('epochs', [])
        if not history or any(not math.isfinite(row['validation_mse']) for row in history):
            raise ValueError('invalid selection history')
        best = min(history, key=lambda row: row['validation_mse'])
        if (best['validation_mse'] != metrics.get('best_validation_mse') or payload.get('epoch') != best['epoch'] or
            payload.get('model_config') != vars(model_config) or payload.get('training_config') != vars(train_config) or
            payload.get('data_hash') != _fingerprint(data['train']) or payload.get('metadata', {}).get('provenance') != provenance):
            raise ValueError('checkpoint selection or training data mismatch')
        models[kind] = load_mapper(path, device=device)
        if sha(path) != before:
            raise ValueError('checkpoint changed during load')
        evidence[kind] = {'checkpoint_sha256': before, 'config_sha256': sha(root / 'config.json'),
                          'metrics_sha256': sha(root / 'metrics.json'), 'epoch': best['epoch'],
                          'validation_mse': best['validation_mse'], 'trial_index': config['trial_index']}
    return models, evidence, provenance


def compare_teacher_provenance(training, test):
    """Compare complete provenance, allowing only the train/validation-to-test split change.

    Each record must still be checked against its own unmodified provenance.
    Canonical JSON comparisons distinguish JSON types and retain unknown fields.
    Legacy identical provenance without a splits field remains supported.
    """
    if not isinstance(training, dict) or not isinstance(test, dict):
        raise ValueError('test teacher and mapper training provenance differ')
    train_settings, test_settings = training.get('settings'), test.get('settings')
    if not isinstance(train_settings, dict) or not isinstance(test_settings, dict):
        raise ValueError('test teacher and mapper training provenance differ')
    train_splits, test_splits = train_settings.get('splits'), test_settings.get('splits')
    # Identical provenance is allowed (same teacher package for train + held-out test rows).
    # Check that before the asymmetric train/val vs test-only split gate.
    train_bytes, test_bytes = teacher.canonical(training), teacher.canonical(test)
    if train_bytes == test_bytes:
        # Identical packages are only valid when splits are omitted (legacy) or the
        # shared package still covers train+validation rows used by the export.
        if 'splits' not in train_settings:
            mode = 'identical'
        elif (isinstance(train_splits, list) and all(isinstance(x, str) for x in train_splits)
              and len(train_splits) == len(set(train_splits))
              and {'train', 'validation'} <= set(train_splits) <= {'train', 'validation', 'test'}):
            mode = 'identical'
        else:
            raise ValueError('test teacher and mapper training provenance differ: unexpected split change')
    elif 'splits' in train_settings or 'splits' in test_settings:
        def valid_splits(value, required):
            return (isinstance(value, list) and all(isinstance(x, str) for x in value)
                    and len(value) == len(set(value)) and set(value) <= {'train', 'validation', 'test'}
                    and required <= set(value))
        if not valid_splits(train_splits, {'train', 'validation'}) or not valid_splits(test_splits, {'test'}):
            raise ValueError('test teacher and mapper training provenance differ: invalid splits')
        if (not isinstance(train_splits, list) or set(train_splits) != {'train', 'validation'}
                or test_splits != ['test']):
            raise ValueError('test teacher and mapper training provenance differ: unexpected split change')
        # Copy only the two dictionaries on the modified path; do not mutate input.
        train_common = {**training, 'settings': {k: v for k, v in train_settings.items() if k != 'splits'}}
        test_common = {**test, 'settings': {k: v for k, v in test_settings.items() if k != 'splits'}}
        if teacher.canonical(train_common) != teacher.canonical(test_common):
            raise ValueError('test teacher and mapper training provenance differ beyond splits')
        mode = 'train-validation-to-test'
    else:
        raise ValueError('test teacher and mapper training provenance differ')
    return {'comparison': mode, 'training_provenance_sha256': hashlib.sha256(train_bytes).hexdigest(),
            'test_provenance_sha256': hashlib.sha256(test_bytes).hexdigest(),
            'hash_encoding': 'canonical JSON (sorted keys, compact UTF-8)'}


def test_records(dataset, export_provenance):
    root = Path(dataset)
    raw = (root / 'manifest.json').read_bytes()
    manifest = teacher.td._parse(raw)
    provenance = teacher.td._parse((root / 'provenance.json').read_bytes())
    if provenance.get('manifest_raw_sha256') != hashlib.sha256(raw).hexdigest():
        raise ValueError('teacher manifest mismatch')
    declared = export_provenance['declared_provenance']
    if declared['source'].get('manifest_sha256') != hashlib.sha256(raw).hexdigest():
        raise ValueError('test teacher and mapper training provenance differ: manifest')
    compare_teacher_provenance(declared['teacher'].get('teacher_provenance'), provenance)
    settings = provenance.get('settings', {})
    if (settings.get('initial_noise') != 'CPU torch.randn float32 seeded by manifest uint64; cast CUDA float16' or
        settings.get('steps') != 1 or settings.get('guidance_scale') != 0.0 or settings.get('resolution') != 512 or
        settings.get('pipeline_seed') != 2718 or settings.get('points') != 50 or settings.get('updates') != 49 or
        settings.get('embedding') != 'SD-Turbo CLIPTextModel pooler_output, max_length padding/truncation'):
        raise ValueError('unsupported teacher generation convention')
    entries = teacher.td.expected_records(manifest)
    metadata = {r['id']: r for r in manifest['prompts']}
    keys = sorted((k for k, v in entries.items() if v['split'] == 'test'), key=lambda k: (k[0], int(k[1])))
    if not keys:
        raise ValueError('no test pairs')
    records, prompt_embeddings = [], {}
    for key in keys:
        path = root / 'records' / teacher.key_name(key)
        if path.is_symlink() or not path.is_file():
            raise ValueError('missing or unsafe test record')
        before = sha(path)
        tensors, trajectory = teacher.read_record(path, manifest, key, provenance)
        if sha(path) != before:
            raise ValueError('teacher record changed during read')
        z = tensors['initial_latent']
        expected = torch.randn((1, 4, 64, 64), generator=torch.Generator(device='cpu').manual_seed(int(key[1])), dtype=torch.float32).half().float()
        if z.shape != expected.shape or not torch.equal(z, expected):
            raise ValueError('stored initial noise differs from seeded FP16 convention')
        target = tensors['optimized_latent']
        if not torch.equal(target, target.half().float()):
            raise ValueError('teacher target is not representable in original FP16 convention')
        embedding = tensors['prompt_embedding']
        if key[0] in prompt_embeddings and not torch.equal(prompt_embeddings[key[0]], embedding):
            raise ValueError('prompt embeddings differ across seeds')
        prompt_embeddings[key[0]] = embedding
        row = metadata[key[0]]
        if row.get('category') not in ('color', 'shape', 'texture') or not row.get('group_id'):
            raise ValueError('missing test category or group')
        records.append((key, row, tensors, trajectory, before))
    return manifest, provenance, records


def load_pipeline(checkout, root, revisions, hashes, device):
    if device.type != 'cuda' or not torch.cuda.is_available():
        raise RuntimeError('real image generation requires CUDA')
    if os.environ.get('HF_HUB_OFFLINE') != '1' or os.environ.get('TRANSFORMERS_OFFLINE') != '1':
        raise RuntimeError('set offline flags before process start')
    verify_upstream_checkout(checkout)
    verify_sd(root, revisions, hashes)
    sys.path.insert(0, str(Path(checkout).resolve()))
    from models.RewardStableDiffusion import RewardStableDiffusion
    from diffusers import EulerDiscreteScheduler
    pipe = RewardStableDiffusion.from_pretrained(str(root), torch_dtype=torch.float16, variant='fp16',
                                                  use_safetensors=True, local_files_only=True, memsave=True).to(device)
    if not isinstance(pipe.scheduler, EulerDiscreteScheduler) or pipe.scheduler.config.timestep_spacing != 'trailing':
        raise ValueError('unexpected scheduler')
    # Pinned memsave Dropout passes self.train (method) instead of self.training (bool).
    # Decode hits VAE Dropout; match reno_kaggle_diagnostic and patch UNet+VAE+text_encoder.
    try:
        from .reno_kaggle_diagnostic import _replace_broken_memsave_dropout
    except ImportError:
        from reno_kaggle_diagnostic import _replace_broken_memsave_dropout
    counts = {
        'unet': _replace_broken_memsave_dropout(pipe.unet),
        'vae': _replace_broken_memsave_dropout(pipe.vae),
        'text_encoder': _replace_broken_memsave_dropout(pipe.text_encoder),
    }
    if counts['unet'] < 1 or counts['vae'] < 1:
        raise RuntimeError(
            f'expected memsave dropout replacements in UNet and VAE for held-out generation; got {counts}'
        )
    pipe._reno_memsave_dropout_replacements = counts
    verify_sd(root, revisions, hashes)
    return pipe


def _atomic_write(path, writer):
    """Publish a complete file exclusively; temporary files are never checkpoints."""
    path = Path(path)
    fd, temp = tempfile.mkstemp(prefix='.pending-', dir=path.parent)
    try:
        with os.fdopen(fd, 'wb') as stream:
            writer(stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temp, path)
    finally:
        os.unlink(temp)


def _write_json(path, value):
    raw = json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode() + b'\n'
    _atomic_write(path, lambda stream: stream.write(raw))


def _save_npy(path, tensor):
    _atomic_write(path, lambda stream: np.save(stream, tensor.detach().cpu().float().numpy()[0], allow_pickle=False))
    return {'path': str(path), 'sha256': sha(path)}


def _sync(device):
    if device.type == 'cuda':
        torch.cuda.synchronize(device)


def _pair_id(key):
    return hashlib.sha256(json.dumps(list(key), ensure_ascii=False, separators=(',', ':')).encode()).hexdigest()


def _checkpoint_row(row, root):
    """Use portable relative paths, never trust original absolute mount locations."""
    row = dict(row)
    row['image_path'] = Path(row['image_path']).relative_to(root).as_posix()
    for field in ('initial', 'teacher', 'output'):
        row[field] = dict(row[field])
        row[field]['path'] = Path(row[field]['path']).relative_to(root).as_posix()
    return row


def _restore_row(row, root):
    row = dict(row)
    row['image_path'] = str(root / row['image_path'])
    for field in ('initial', 'teacher', 'output'):
        row[field] = dict(row[field], path=str(root / row[field]['path']))
    return row


def _validate_prior(prior, context, records, mapper_seed):
    """Validate every committed checkpoint before copying or skipping any work.

    Incomplete, uncommitted files are ignored; checkpoints and their artifacts
    must be intact. The prior is operator-trusted, not cryptographically signed.
    """
    prior = Path(prior)
    if prior.is_symlink() or not prior.is_dir():
        raise ValueError('invalid prior generation directory')
    prior = prior.resolve()
    for path in prior.rglob('*'):
        if path.is_symlink() or not (path.is_file() or path.is_dir()):
            raise ValueError('unsafe prior output entry')
    identity_path = prior / 'resume-identity.json'
    if not identity_path.is_file() or teacher.canonical(teacher.td._parse(identity_path.read_bytes())) != teacher.canonical(context):
        raise ValueError('prior resume identity mismatch')
    if not isinstance(context, dict) or context.get('mapper_seed') != mapper_seed or type(context.get('mapper_seed')) is not int:
        raise ValueError('resume mapper seed mismatch')
    expected = {_pair_id(key): (key, row, tensors, trajectory, record_hash)
                for key, row, tensors, trajectory, record_hash in records}
    if len(expected) != len(records):
        raise ValueError('duplicate generation pair')
    checkpoints = prior / 'checkpoints'
    if not checkpoints.is_dir():
        raise ValueError('missing checkpoints directory')
    found = {}
    for entry in sorted(checkpoints.iterdir()):
        if entry.is_file() and entry.name.startswith('.pending-'):
            continue  # atomic write was interrupted before publication
        if not entry.is_file() or entry.suffix != '.json':
            raise ValueError('invalid checkpoint entry')
        row = teacher.td._parse(entry.read_bytes())
        if not isinstance(row, dict):
            raise ValueError('invalid checkpoint record')
        pair, method = entry.stem.rsplit('--', 1) if '--' in entry.stem else ('', '')
        if pair not in expected or method not in METHODS or (pair, method) in found:
            raise ValueError('unknown or duplicate checkpoint')
        key, info, tensors, trajectory, record_hash = expected[pair]
        sample_id = json.dumps(list(key), ensure_ascii=False, separators=(',', ':'))
        expected_fields = {'prompt_id': key[0], 'seed': key[1], 'prompt': info['text'],
                           'category': info['category'], 'group_id': info['group_id'], 'method': method,
                           'teacher_record_sha256': record_hash, 'teacher_best_index': trajectory['best_index'],
                           'mapper_seed': None if method in ('random', 'teacher') else derive_sample_seed(mapper_seed, STREAM, sample_id)}
        if any(row.get(k) != v or type(row.get(k)) is not type(v) for k, v in expected_fields.items()):
            raise ValueError('checkpoint pair identity mismatch')
        if set(row) != set(expected_fields) | {'image_path', 'image_sha256', 'initial', 'teacher', 'output', 'generation_seconds'}:
            raise ValueError('invalid checkpoint fields')
        seconds = row['generation_seconds']
        if type(seconds) not in (float, int) or not math.isfinite(seconds) or seconds < 0:
            raise ValueError('invalid checkpoint timing')
        paths = {'image_path': (f'{pair}/{method}.png', row['image_sha256']),
                 'initial': (f'{pair}/initial.npy', None), 'teacher': (f'{pair}/teacher.npy', None),
                 'output': (f'{pair}/{method}-output.npy', None)}
        for field, (relative, digest) in paths.items():
            if field == 'image_path':
                name = row[field]
            else:
                ref = row[field]
                if not isinstance(ref, dict) or set(ref) != {'path', 'sha256'}:
                    raise ValueError('invalid checkpoint artifact reference')
                name, digest = ref['path'], ref['sha256']
            path = prior / relative
            if name != relative or not isinstance(digest, str) or not re.fullmatch('[0-9a-f]{64}', digest) or not path.is_file() or sha(path) != digest:
                raise ValueError('checkpoint artifact hash mismatch')
        with Image.open(prior / row['image_path']) as image:
            if image.format != 'PNG' or image.size != (512, 512) or image.mode != 'RGB':
                raise ValueError('invalid checkpoint image')
            image.verify()
        for field, tensor_name in (('initial', 'initial_latent'), ('teacher', 'optimized_latent'), ('output', None)):
            array = np.load(prior / row[field]['path'], allow_pickle=False)
            if array.shape != (4, 64, 64) or array.dtype != np.float32 or not np.isfinite(array).all():
                raise ValueError('invalid checkpoint latent')
            if tensor_name and not np.array_equal(array, tensors[tensor_name].detach().cpu().float().numpy()[0]):
                raise ValueError('checkpoint input latent mismatch')
            if field == 'output' and method in ('random', 'teacher'):
                tensor = tensors['initial_latent' if method == 'random' else 'optimized_latent']
                if not np.array_equal(array, tensor.detach().cpu().half().float().numpy()[0]):
                    raise ValueError('checkpoint output latent mismatch')
        found[(pair, method)] = row
    return prior, found


def generate(records, models, pipe, output, *, mapper_seed, device, resume_context=None, resume_from=None):
    """Generate into a new directory; optionally import validated trusted checkpoints."""
    if type(mapper_seed) is not int or not 0 <= mapper_seed < 2**63:
        raise ValueError('invalid mapper seed')
    if resume_context is not None and (not isinstance(resume_context, dict) or
                                       type(resume_context.get('mapper_seed')) is not int or
                                       resume_context['mapper_seed'] != mapper_seed):
        raise ValueError('resume mapper seed mismatch')
    if resume_from is not None and resume_context is None:
        raise ValueError('resume requires a complete run identity')
    keys = [_pair_id(record[0]) for record in records]
    if len(set(keys)) != len(keys):
        raise ValueError('duplicate generation pair')
    prior, completed = (None, {})
    if resume_from is not None:
        prior, completed = _validate_prior(resume_from, resume_context, records, mapper_seed)
    out = Path(output).resolve()
    out.mkdir(parents=True, exist_ok=False)
    (out / 'checkpoints').mkdir()
    if resume_context is not None:
        _write_json(out / 'resume-identity.json', resume_context)
    generated = []
    m3_failures = []
    journal = out / 'completed-images.jsonl'
    print(f'Generating {len(records)} pairs, {len(METHODS)} methods each', flush=True)
    for pair_index, (key, row, tensors, trajectory, record_hash) in enumerate(records, 1):
        print(f'Generation pair {pair_index}/{len(records)}', flush=True)
        sample_id = json.dumps(list(key), ensure_ascii=False, separators=(',', ':'))
        pair = hashlib.sha256(sample_id.encode()).hexdigest()
        folder = out / pair
        folder.mkdir()
        z, text, target = (tensors[n] for n in ('initial_latent', 'prompt_embedding', 'optimized_latent'))
        initial_ref = _save_npy(folder / 'initial.npy', z)
        teacher_ref = _save_npy(folder / 'teacher.npy', target)
        for method in METHODS:
            checkpoint = out / 'checkpoints' / f'{pair}--{method}.json'
            if (pair, method) in completed:
                saved = completed[(pair, method)]
                for field, relative in (('image_path', saved['image_path']), ('output', saved['output']['path'])):
                    with (prior / relative).open('rb') as source:
                        _atomic_write(out / relative, lambda target: shutil.copyfileobj(source, target))
                    expected_hash = saved['image_sha256'] if field == 'image_path' else saved['output']['sha256']
                    if sha(out / relative) != expected_hash:
                        raise ValueError('checkpoint artifact changed during copy')
                for field, ref in (('initial', initial_ref), ('teacher', teacher_ref)):
                    if saved[field]['sha256'] != ref['sha256']:
                        raise ValueError('checkpoint input encoding mismatch')
                _write_json(checkpoint, saved)
                record = _restore_row(saved, out)
                generated.append(record)
                with journal.open('a', encoding='utf8') as stream:
                    stream.write(json.dumps(record, sort_keys=True, allow_nan=False) + '\n')
                    stream.flush(); os.fsync(stream.fileno())
                print(f'  restored {method}', flush=True)
                continue
            _sync(device)
            started = time.perf_counter()
            mapper_rng = None
            if method == 'random':
                mapped = z
            elif method == 'teacher':
                mapped = target
            else:
                kind = method[:2]
                steps = int(method.split('_')[1]) if kind == 'm3' else 1
                mapped, seeds = map_individually(models[kind], z.to(device), text.to(device), [sample_id],
                                                  master_seed=mapper_seed, stream=STREAM, sample_steps=steps, prior_mean=False)
                mapper_rng = seeds[0]
            # Teacher records store pre-prepare_latents FP16 values; never pre-scale.
            input_latent = mapped.to(device=device, dtype=torch.float16)
            if not torch.isfinite(input_latent).all():
                if method.startswith('m3'):
                    # Selected M3 checkpoint is numerically broken (val MSE ~1e3); do not abort M1/M2.
                    fail = {'pair': pair, 'method': method, 'reason': 'nonfinite_mapped_latent',
                            'prompt_id': key[0], 'seed': key[1]}
                    m3_failures.append(fail)
                    _write_json(checkpoint, {'schema': 'heldout-method-failure-v1', **fail})
                    print(f'  skip {method}: nonfinite mapped latent', flush=True)
                    continue
                raise ValueError('nonfinite generation latent')
            generator = torch.Generator(device=device).manual_seed(2718)
            with torch.no_grad():
                image = pipe.apply(latents=input_latent, prompt=row['text'], generator=generator,
                                   num_inference_steps=1, guidance_scale=0.0, height=512, width=512)
            _sync(device)
            elapsed = time.perf_counter() - started
            if image.shape != (1, 3, 512, 512) or not torch.isfinite(image).all():
                if method.startswith('m3'):
                    fail = {'pair': pair, 'method': method, 'reason': 'invalid_generated_image',
                            'prompt_id': key[0], 'seed': key[1], 'shape': list(image.shape),
                            'finite': bool(torch.isfinite(image).all())}
                    m3_failures.append(fail)
                    _write_json(checkpoint, {'schema': 'heldout-method-failure-v1', **fail})
                    print(f'  skip {method}: invalid generated image tensor', flush=True)
                    continue
                raise ValueError('invalid generated image tensor')
            array = (image.detach().float().cpu().clamp(0, 1).permute(0, 2, 3, 1).numpy()[0] * 255).round().astype('uint8')
            image_path = folder / (method + '.png')
            _atomic_write(image_path, lambda stream: Image.fromarray(array).save(stream, format='PNG'))
            # Save exactly the FP16-quantized input used by the generator, in float32 .npy.
            output_ref = _save_npy(folder / (method + '-output.npy'), input_latent)
            record = {'prompt_id': key[0], 'seed': key[1], 'prompt': row['text'],
                      'category': row['category'], 'group_id': row['group_id'], 'method': method,
                      'image_path': str(image_path), 'image_sha256': sha(image_path),
                      'initial': initial_ref, 'teacher': teacher_ref, 'output': output_ref,
                      'generation_seconds': elapsed, 'mapper_seed': mapper_rng,
                      'teacher_record_sha256': record_hash, 'teacher_best_index': trajectory['best_index']}
            # Publish the checkpoint only after all three artifacts are complete.
            _write_json(checkpoint, _checkpoint_row(record, out))
            generated.append(record)
            # The journal is informational; per-method atomic checkpoints are authoritative.
            with journal.open('a', encoding='utf8') as stream:
                stream.write(json.dumps(record, sort_keys=True, allow_nan=False) + '\n')
                stream.flush()
                os.fsync(stream.fileno())
            print(f'  completed {method} ({len(generated)}/{len(records) * len(METHODS)})', flush=True)
    if m3_failures:
        _write_json(out / 'm3_failures.json', {
            'schema': 'heldout-m3-failures-v1',
            'n': len(m3_failures),
            'note': 'Selected M3 checkpoint yields nonfinite/invalid images; skipped without aborting other methods.',
            'failures': m3_failures,
        })
        print(f'M3 soft-failures recorded: {len(m3_failures)}', flush=True)
    return generated


def stage_vqa(records, output, source):
    out = Path(output).resolve()
    if out.exists():
        raise FileExistsError(out)
    vqa.verify_source(source)
    groups = {}
    for row in records:
        key = (row['category'], row['method'])
        entry = vqa.ImageEntry(row['prompt_id'], row['prompt'], row['seed'],
                               hashlib.sha256((row['prompt_id'] + '\0' + row['seed'] + '\0' + row['method']).encode()).hexdigest(),
                               row['image_path'], row['method'], row['category'], row['group_id'])
        groups.setdefault(key, []).append(entry)
    out.mkdir(parents=True, exist_ok=False)
    for (category, method), entries in sorted(groups.items()):
        vqa.prepare_run(entries, out / (category + '-' + method), source)
    return [str(out / (cat + '-' + method)) for cat, method in sorted(groups)]


def run(dataset, export, selection_path, inputs_path, output, *, release_test, mapper_seed, vqa_source=None,
        resume_from=None, execution_identity=None):
    if release_test is not True:
        raise PermissionError('explicit test release required')
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    if not torch.cuda.is_available():
        raise RuntimeError('real image generation requires CUDA')
    device = torch.device('cuda', torch.cuda.current_device())
    if os.environ['CUBLAS_WORKSPACE_CONFIG'] not in (':4096:8', ':16:8'):
        raise ValueError('invalid deterministic CUDA workspace')
    torch.use_deterministic_algorithms(True, warn_only=True)
    selection_file = Path(selection_path).resolve()
    selected = teacher.td._parse(selection_file.read_bytes())
    if not isinstance(selected, dict):
        raise ValueError('invalid checkpoint selection')
    for spec in selected.values():
        if not isinstance(spec, dict) or not isinstance(spec.get('run'), str):
            raise ValueError('invalid selected run path')
        spec['run'] = str((selection_file.parent / spec['run']).resolve())
    inputs = teacher.td._parse(Path(inputs_path).read_bytes())
    models, selection, export_provenance = load_selected(export, selected, device=device)
    manifest, provenance, records = test_records(dataset, export_provenance)
    if inputs['revisions'] != provenance['model_revisions'] or inputs['hashes']['sd_turbo'] != provenance['model_hashes']['sd_turbo']:
        raise ValueError('generator inventory differs from teacher provenance')
    if vqa_source:
        vqa.verify_source(vqa_source)
    pipe = load_pipeline(inputs['checkout'], inputs['roots']['sd_turbo'], inputs['revisions'], inputs['hashes'], device)
    torch.cuda.reset_peak_memory_stats(device)
    pipe.scheduler.set_timesteps(1, device=device)
    scheduler = {'class': type(pipe.scheduler).__name__, 'config': dict(pipe.scheduler.config),
                 'init_noise_sigma': float(pipe.scheduler.init_noise_sigma),
                 'timesteps': pipe.scheduler.timesteps.detach().cpu().tolist()}
    # The mapper uses stored pooled embeddings. Check runtime text encoding on each test prompt.
    checked = set()
    for key, row, tensors, _, _ in records:
        if key[0] not in checked:
            if not torch.equal(teacher.prompt_embedding(pipe, row['text']), tensors['prompt_embedding']):
                raise ValueError('runtime pooled text embedding differs from teacher record')
            checked.add(key[0])
    # Bind checkpoint reuse to all inputs and to the execution environment, not
    # just filenames. The operator must trust custody of the previous output.
    packages = {}
    for name in ('torch', 'torchvision', 'diffusers', 'transformers', 'safetensors', 'Pillow', 'memsave-torch', 'numpy'):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    context = {'schema': 'heldout-resume-identity-v1', 'manifest_sha256': provenance['manifest_raw_sha256'],
               'selection_file_sha256': sha(selection_path), 'inputs_file_sha256': sha(inputs_path),
               'selection': selection, 'teacher_provenance': provenance,
               'training_export_provenance': export_provenance, 'mapper_seed': mapper_seed,
               'methods': list(METHODS), 'stream': STREAM, 'pipeline_seed': 2718,
               'records': [{'pair': _pair_id(key), 'teacher_record_sha256': record_hash}
                           for key, _, _, _, record_hash in records],
               'scheduler': scheduler, 'packages': packages, 'python': platform.python_version(),
               'platform': platform.platform(), 'device': str(device),
               'gpu_capability': list(torch.cuda.get_device_capability(device)),
               'deterministic_algorithms': torch.are_deterministic_algorithms_enabled(),
               'cudnn_benchmark': torch.backends.cudnn.benchmark,
               'cudnn_deterministic': torch.backends.cudnn.deterministic,
               'matmul_tf32': torch.backends.cuda.matmul.allow_tf32, 'cudnn_tf32': torch.backends.cudnn.allow_tf32,
               'gpu_name': torch.cuda.get_device_name(device), 'torch_cuda': torch.version.cuda,
               'cudnn': torch.backends.cudnn.version(), 'cublas_workspace_config': os.environ['CUBLAS_WORKSPACE_CONFIG'],
               'code_sha256': {p.name: sha(p) for p in sorted(Path(__file__).parent.glob('*.py'))},
               'execution_identity': execution_identity}
    generated = generate(records, models, pipe, output, mapper_seed=mapper_seed, device=device,
                         resume_context=context, resume_from=resume_from)
    out = Path(output).resolve()
    runs = stage_vqa(generated, out / 'vqa', vqa_source) if vqa_source else []
    versions = {}
    for name in ('torch', 'diffusers', 'transformers', 'safetensors', 'Pillow', 'memsave-torch'):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    summary = {'schema': 'heldout-generated-images-v1', 'split': 'test', 'methods': METHODS,
               'selection': selection, 'selection_file_sha256': sha(selection_path), 'inputs_file_sha256': sha(inputs_path),
               'manifest_sha256': provenance['manifest_raw_sha256'], 'teacher_provenance': provenance,
               'training_export_provenance': export_provenance,
               'teacher_provenance_comparison': compare_teacher_provenance(
                   export_provenance['declared_provenance']['teacher']['teacher_provenance'], provenance),
               'mapper_seed': mapper_seed, 'mapper_stream': STREAM,
               'pipeline_seed': 2718, 'scheduler': scheduler, 'versions': versions, 'python': platform.python_version(),
               'device': str(device), 'gpu_name': torch.cuda.get_device_name(device), 'torch_cuda': torch.version.cuda,
               'gpu_total_bytes': torch.cuda.get_device_properties(device).total_memory,
               'peak_allocated_bytes': torch.cuda.max_memory_allocated(device),
               'peak_reserved_bytes': torch.cuda.max_memory_reserved(device),
               'deterministic_algorithms': torch.are_deterministic_algorithms_enabled(),
               'cublas_workspace_config': os.environ['CUBLAS_WORKSPACE_CONFIG'],
               'code_sha256': {p.name: sha(p) for p in sorted(Path(__file__).parent.glob('*.py'))},
               'code_revision': sweep.revision(), 'vqa_runs': runs, 'records': generated,
               'resume': {'prior_generated_directory': str(Path(resume_from).resolve()) if resume_from is not None else None,
                          'limitation': 'Prior checkpoints are operator-trusted; generation timings may span attempts. VQA restarts.'},
               'limitations': ['Test release is an operator assertion, not custody evidence.',
                               'No identity reconstruction or actual scheduler scaling equivalence is established.',
                               'Teacher timing excludes trajectory optimization; generation timing excludes model loading and PNG encoding.',
                               'Hashes do not prove authenticity, semantic independence, teacher correctness or actual execution.',
                               'Official VQA is staged only; invocation and evaluator model provenance remain separate.',
                               'Selected M3 may soft-fail with nonfinite/invalid images (see m3_failures.json); do not invent M3 VQA.']}
    m3_fail_path = out / 'm3_failures.json'
    if m3_fail_path.is_file():
        summary['m3_failures'] = teacher.td._parse(m3_fail_path.read_bytes())
    # Refuse to publish a mixed result if checkpoint, model, teacher or selection
    # inputs changed while this attempt ran.
    if (sha(selection_path) != context['selection_file_sha256'] or sha(inputs_path) != context['inputs_file_sha256'] or
            {p.name: sha(p) for p in sorted(Path(__file__).parent.glob('*.py'))} != context['code_sha256']):
        raise ValueError('generation inputs changed during execution')
    final_models, final_selection, final_export = load_selected(export, selected, device='cpu')
    del final_models
    _, final_provenance, final_records = test_records(dataset, final_export)
    if (teacher.canonical(final_selection) != teacher.canonical(selection) or
            teacher.canonical(final_export) != teacher.canonical(export_provenance) or
            teacher.canonical(final_provenance) != teacher.canonical(provenance) or
            [(_pair_id(key), record_hash) for key, _, _, _, record_hash in final_records] !=
            [(_pair_id(key), record_hash) for key, _, _, _, record_hash in records]):
        raise ValueError('generation inputs changed during execution')
    verify_sd(inputs['roots']['sd_turbo'], inputs['revisions'], inputs['hashes'])
    verify_upstream_checkout(inputs['checkout'])
    _write_json(out / 'generation.json', summary)
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', required=True)
    p.add_argument('--export', required=True)
    p.add_argument('--selection', required=True, help='JSON mapping m1/m2/m3 to run and frozen checkpoint_sha256')
    p.add_argument('--inputs', required=True, help='teacher input configuration with roots/revisions/hashes/checkout')
    p.add_argument('--output', required=True, help='new output directory')
    p.add_argument('--mapper-seed', type=int, required=True)
    p.add_argument('--release-test', action='store_true')
    p.add_argument('--vqa-source', help='optional verified official source checkout for staging')
    p.add_argument('--resume-from', help='trusted previous generated directory; output remains a fresh directory')
    a = p.parse_args()
    run(a.dataset, a.export, a.selection, a.inputs, a.output, release_test=a.release_test,
        mapper_seed=a.mapper_seed, vqa_source=a.vqa_source, resume_from=a.resume_from)


if __name__ == '__main__':
    main()
