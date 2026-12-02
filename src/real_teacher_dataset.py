"""Real ReNO teacher generation and immutable per-pair storage.

This is exploratory data generation, not split release or proof of numerical
ReNO equivalence. The source manifest is validated against all pinned source
bytes, but its semantic review and test custody remain separate. Test data are
not generated unless explicitly selected. Interrupted trajectories restart from
initial noise; point snapshots are evidence, not optimizer checkpoints.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import shutil
import subprocess
import tempfile

import numpy as np
from PIL import Image
import time
import traceback

import torch
from safetensors.torch import load as load_tensors, save as save_tensors

try:
    from . import teacher_dataset as td
    from .t2i_prompt_manifest import validate_full_source_manifest
    from .t2i_approved_bounded import (
        validate_approved_bounded_manifest, LIMITATIONS as BOUNDED_LIMITATIONS,
        EXPLORATORY_SCALE_LIMITATIONS,
    )
    from .reno_teacher import run_trajectory, REWARD_WEIGHTS
except ImportError:
    import teacher_dataset as td
    from t2i_prompt_manifest import validate_full_source_manifest
    from t2i_approved_bounded import (
        validate_approved_bounded_manifest, LIMITATIONS as BOUNDED_LIMITATIONS,
        EXPLORATORY_SCALE_LIMITATIONS,
    )
    from reno_teacher import run_trajectory, REWARD_WEIGHTS

SCHEMA = 'reno-real-teacher-v1'
# Independently documented candidate v2 with an unresolved cross-split relation.
FAILED_MANIFEST_SHA256 = '8e84cbc3dd6f8ebd440da00aa5326bbee1254d99165e4925964c5308ec469ade'


class CooperativeDeadline(TimeoutError):
    """A planned stop; completed pairs remain durable, current pair restarts."""


def reject_failed_manifest(raw):
    if hashlib.sha256(raw).hexdigest() == FAILED_MANIFEST_SHA256:
        raise ValueError('known failed candidate v2 is not a production split')


def validate_teacher_manifest(raw, manifest, source_root, *, split_design):
    """Explicitly choose the original validator or the approved bounded design."""
    reject_failed_manifest(raw)
    if td._parse(raw) != manifest:
        raise ValueError('manifest bytes and parsed object differ')
    if split_design == 'full-source':
        validate_full_source_manifest(manifest, Path(source_root))
    elif split_design == 'approved-automated-bounded':
        validate_approved_bounded_manifest(raw, manifest, Path(source_root))
    elif split_design == 'exploratory-scale':
        try:
            from .t2i_approved_bounded import validate_exploratory_scale_manifest
        except ImportError:
            from t2i_approved_bounded import validate_exploratory_scale_manifest
        validate_exploratory_scale_manifest(raw, manifest, Path(source_root))
    else:
        raise ValueError('unsupported split design')


def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(',', ':'), ensure_ascii=False, allow_nan=False).encode()


def digest(data):
    return hashlib.sha256(data).hexdigest()


def atomic(path, data, *, exclusive=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp = tempfile.mkstemp(prefix='.tmp-', dir=path.parent)
    try:
        with os.fdopen(fd, 'wb') as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        if exclusive:
            os.link(temp, path)
            os.unlink(temp)
        else:
            os.replace(temp, path)
        directory = os.open(path.parent, os.O_RDONLY | getattr(os, 'O_DIRECTORY', 0))
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        if os.path.exists(temp):
            os.unlink(temp)


def atomic_json(path, obj, **kwargs):
    atomic(path, canonical(obj) + b'\n', **kwargs)


def key_name(key):
    return digest(canonical(list(key))) + '.json'


def create_record(root, manifest, key, result, embedding, provenance):
    entries, manifest_hash = td._manifest(manifest)
    if key not in entries:
        raise ValueError('pair absent from manifest')
    trace = result.trace
    if (len(trace) != 50 or result.updates != 49 or
            [r['index'] for r in trace] != list(range(50))):
        raise ValueError('expected exactly 50 points and 49 updates')
    losses = [row['weighted_reward_loss'] for row in trace]
    if any(not math.isfinite(x) for x in losses) or result.best_index != min(range(50), key=losses.__getitem__):
        raise ValueError('best index must be first minimum weighted reward loss')
    z, target, text = td._tensors(result.initial_latent.float(), result.best_latent.float(), embedding.float())
    raw = save_tensors({'initial_latent': z, 'optimized_latent': target, 'prompt_embedding': text})
    payload = {'schema': SCHEMA, 'manifest_sha256': manifest_hash, 'record': entries[key],
               'provenance': provenance, 'teacher': {'best_index': result.best_index, 'updates': result.updates,
               'trace': trace}, 'tensors_sha256': digest(raw), 'tensors_base64': base64.b64encode(raw).decode()}
    envelope = {'payload': payload, 'sha256': digest(canonical(payload))}
    atomic(Path(root) / key_name(key), canonical(envelope), exclusive=True)


def read_record(path, manifest, key, provenance):
    raw = Path(path).read_bytes()
    if len(raw) > td._MAX_RECORD_BYTES:
        raise ValueError('record exceeds size limit')
    env = td._parse(raw)
    if canonical(env) != raw or set(env) != {'payload', 'sha256'}:
        raise ValueError('invalid record envelope')
    p = env['payload']
    entries, mh = td._manifest(manifest)
    if (env['sha256'] != digest(canonical(p)) or p.get('schema') != SCHEMA or
            p.get('manifest_sha256') != mh or p.get('record') != entries[key] or p.get('provenance') != provenance):
        raise ValueError('record, manifest or provenance mismatch')
    data = base64.b64decode(p['tensors_base64'], validate=True)
    if digest(data) != p['tensors_sha256']:
        raise ValueError('tensor checksum mismatch')
    tensors = load_tensors(data)
    if set(tensors) != {'initial_latent', 'optimized_latent', 'prompt_embedding'}:
        raise ValueError('tensor names mismatch')
    td._tensors(tensors['initial_latent'], tensors['optimized_latent'], tensors['prompt_embedding'])
    teacher = p['teacher']
    trace = teacher['trace']
    if len(trace) != 50 or teacher['updates'] != 49 or [r['index'] for r in trace] != list(range(50)):
        raise ValueError('invalid trajectory')
    losses = [r['weighted_reward_loss'] for r in trace]
    if any(not math.isfinite(x) for x in losses) or teacher['best_index'] != min(range(50), key=losses.__getitem__):
        raise ValueError('invalid best point')
    return tensors, teacher


def shard_keys(manifest, splits, shard_index, shard_count):
    """SHA-256(canonical JSON [prompt_id, seed]) modulo count; order-independent."""
    if (type(shard_count) is not int or not 1 <= shard_count <= 4096 or
            type(shard_index) is not int or not 0 <= shard_index < shard_count):
        raise ValueError('invalid shard index/count')
    if not splits or len(set(splits)) != len(splits) or any(s not in ('train', 'validation', 'test') for s in splits):
        raise ValueError('invalid split selection')
    entries = td.expected_records(manifest)
    return {k for k, row in entries.items() if row['split'] in splits and
            int(digest(canonical(list(k))), 16) % shard_count == shard_index}


def validate_partition(manifest, splits, shard_count):
    entries = td.expected_records(manifest)
    expected = {key for key, row in entries.items() if row['split'] in splits}
    union = set()
    if type(shard_count) is not int or not 1 <= shard_count <= 4096:
        raise ValueError('invalid shard count')
    partitions = [set() for _ in range(shard_count)]
    for key in expected:
        partitions[int(digest(canonical(list(key))), 16) % shard_count].add(key)
    for group in partitions:
        if union & group:
            raise ValueError('overlapping shard assignment')
        union.update(group)
    if union != expected:
        raise ValueError('incomplete shard assignment')
    return len(expected)


def inspect_records(root, manifest, provenance, splits, *, shard_index=0, shard_count=1):
    expected = shard_keys(manifest, splits, shard_index, shard_count)
    files = {key_name(k): k for k in expected}
    present, prompt_hashes, shapes = set(), {}, None
    for path in Path(root).iterdir():
        if path.name.startswith('.tmp-'):
            continue
        if path.name not in files or not path.is_file() or path.is_symlink():
            raise ValueError('unexpected record file')
        key = files[path.name]
        tensors, _ = read_record(path, manifest, key, provenance)
        current = tuple((tuple(tensors[n].shape), str(tensors[n].dtype)) for n in ('initial_latent', 'optimized_latent', 'prompt_embedding'))
        if shapes is not None and shapes != current:
            raise ValueError('inconsistent tensor shapes')
        shapes = current
        h = digest(tensors['prompt_embedding'].contiguous().view(torch.uint8).numpy().tobytes())
        if key[0] in prompt_hashes and prompt_hashes[key[0]] != h:
            raise ValueError('prompt embeddings differ between seeds')
        prompt_hashes[key[0]] = h
        present.add(key)
    order = lambda k: (k[0], int(k[1]))
    return sorted(present, key=order), sorted(expected - present, key=order)


def load_mapper_tensors(root, manifest, provenance, *, split):
    """Load one complete split as mapper (initial, pooled text, target) tensors.

    This verifies record integrity, not semantic review, release, or test custody.
    Callers must enforce their own split-use policy. No other split is opened.
    """
    if split not in ('train', 'validation', 'test'):
        raise ValueError('invalid split')
    root = Path(root)
    entries = td.expected_records(manifest)
    keys = sorted((k for k, row in entries.items() if row['split'] == split), key=lambda k: (k[0], int(k[1])))
    if not keys:
        raise ValueError('split has no records')
    arrays, shape, embeddings = [], None, {}
    total = 0
    for key in keys:
        path = root / key_name(key)
        if path.is_symlink() or not path.is_file():
            raise ValueError('missing or unsafe split record')
        tensors, _ = read_record(path, manifest, key, provenance)
        values = tuple(tensors[n] for n in ('initial_latent', 'prompt_embedding', 'optimized_latent'))
        this_shape = tuple(tuple(x.shape) for x in values)
        if shape is not None and shape != this_shape:
            raise ValueError('inconsistent tensor shapes')
        shape = this_shape
        text_hash = digest(values[1].contiguous().view(torch.uint8).numpy().tobytes())
        if key[0] in embeddings and embeddings[key[0]] != text_hash:
            raise ValueError('prompt embeddings differ between seeds')
        embeddings[key[0]] = text_hash
        total += sum(x.numel() * x.element_size() for x in values)
        if total > td._MAX_OUTPUT_BYTES:
            raise ValueError('mapper output exceeds size limit')
        arrays.append(values)
    return tuple(torch.cat([v[i] for v in arrays], dim=0) for i in range(3)), keys


def _bundle_name(key):
    return key_name(key)[:-5]


def _validate_bundle(folder, manifest, key, provenance):
    """Verify a completed sidecar before restoring or publishing its record."""
    folder = Path(folder)
    if folder.is_symlink() or not folder.is_dir():
        raise ValueError('unsafe timing bundle')
    expected = {'record.json', 'initial.npy', 'teacher.npy', 'output.npy', 'image.png', 'timing.json'}
    if {p.name for p in folder.iterdir()} != expected:
        raise ValueError('invalid timing bundle entries')
    for path in folder.iterdir():
        if path.is_symlink() or not path.is_file():
            raise ValueError('unsafe timing artifact')
    evidence = td._parse((folder / 'timing.json').read_bytes())
    names = {'record': 'record.json', 'initial': 'initial.npy', 'teacher': 'teacher.npy',
             'output': 'output.npy', 'image': 'image.png'}
    if (evidence.get('schema') != 'teacher-pair-timing-v1' or
            evidence.get('pair') != td.expected_records(manifest)[key] or
            evidence.get('manifest_raw_sha256') != provenance.get('manifest_raw_sha256') or
            evidence.get('provenance_sha256') != digest(canonical(provenance)) or
            evidence.get('artifacts_sha256') != {n: digest((folder / p).read_bytes()) for n, p in names.items()}):
        raise ValueError('timing bundle identity or checksum mismatch')
    tensors, _ = read_record(folder / 'record.json', manifest, key, provenance)
    for name, tensor in [('initial', tensors['initial_latent']), ('teacher', tensors['optimized_latent']),
                         ('output', tensors['optimized_latent'])]:
        arr = np.load(folder / names[name], allow_pickle=False)
        if arr.dtype != np.float32 or not np.array_equal(arr, tensor.numpy()[0]):
            raise ValueError('timing bundle latent mismatch')
    with Image.open(folder / 'image.png') as image:
        if image.format != 'PNG' or image.mode != 'RGB' or image.size != (512, 512):
            raise ValueError('invalid timing bundle image')
    return (folder / 'record.json').read_bytes()


def _restore_bundles(source, dest, manifest, provenance, keys):
    """Copy verified optional sidecars; old shards intentionally have none."""
    source = Path(source) / 'pairs'
    if not source.exists():
        return
    if source.is_symlink() or not source.is_dir():
        raise ValueError('unsafe timing bundle root')
    expected = {_bundle_name(k): k for k in keys}
    for folder in source.iterdir():
        if folder.name not in expected:
            raise ValueError('unexpected timing bundle')
        key = expected[folder.name]
        data = _validate_bundle(folder, manifest, key, provenance)
        target_root = Path(dest) / 'pairs'
        target_root.mkdir(exist_ok=True)
        if target_root.is_symlink() or not target_root.is_dir():
            raise ValueError('unsafe timing bundle destination')
        target = target_root / folder.name
        target.mkdir(exist_ok=True)
        if target.is_symlink() or not target.is_dir():
            raise ValueError('unsafe timing bundle destination')
        for item in folder.iterdir():
            dst = target / item.name
            raw = item.read_bytes()
            if dst.exists():
                if dst.is_symlink() or dst.read_bytes() != raw:
                    raise ValueError('existing timing bundle differs')
            else:
                atomic(dst, raw, exclusive=True)
        record = Path(dest) / 'records' / key_name(key)
        if record.exists():
            if record.is_symlink() or record.read_bytes() != data:
                raise ValueError('timing bundle record differs')
        else:
            atomic(record, data, exclusive=True)


def restore_shard(attachment, output, manifest_path, *, shard_index, shard_count, splits):
    """Copy a verified prior dataset directory from a read-only Kaggle mount.

    Existing destination bytes must match; only expected record names are read.
    Revalidation of full source and runtime provenance happens inside run().
    Kaggle mounts datasets as directories that may themselves be symlinks or
    contain symlinked entries; resolve the mount path before validating.
    Individual entries under a Kaggle mount may be symlinks to storage backend
    files; these are safe to read because Kaggle mounts are read-only.
    """
    source = Path(os.path.realpath(attachment))
    dest = Path(output)
    if not source.is_dir():
        raise ValueError('attachment must be a dataset directory')
    manifest_raw = Path(manifest_path).read_bytes()
    manifest = td._parse(manifest_raw)
    if (source / 'manifest.json').read_bytes() != manifest_raw:
        raise ValueError('attached manifest bytes mismatch')
    provenance = td._parse((source / 'provenance.json').read_bytes())
    info = td._parse((source / 'shard.json').read_bytes())
    expected_info = {'schema': 'reno-shard-v1', 'shard_index': shard_index, 'shard_count': shard_count,
                     'splits': list(splits), 'provenance_sha256': digest(canonical(provenance))}
    if info != expected_info or provenance.get('manifest_raw_sha256') != digest(manifest_raw):
        raise ValueError('attached shard identity mismatch')
    if provenance.get('settings', {}).get('shard_count') != shard_count or provenance['settings'].get('splits') != list(splits):
        raise ValueError('attached settings mismatch')
    present, _ = inspect_records(source / 'records', manifest, provenance, splits, shard_index=shard_index, shard_count=shard_count)
    if dest.is_symlink():
        raise ValueError('unsafe restore destination')
    dest.mkdir(parents=True, exist_ok=True)
    (dest / 'records').mkdir(exist_ok=True)
    existing = list(dest.iterdir())
    if existing and not ((dest / 'provenance.json').is_file() and (dest / 'shard.json').is_file()):
        # A freshly created empty records directory is permitted.
        if any(p.name != 'records' or any(p.iterdir()) for p in existing):
            raise ValueError('incomplete pre-existing restore destination')
    files = ['manifest.json', 'provenance.json', 'shard.json'] + ['records/' + key_name(k) for k in present]
    if (source / 'partial.json').is_file() and not (source / 'partial.json').is_symlink():
        files.append('partial.json')
    for name in files:
        src = Path(os.path.realpath(source / name))
        dst = Path(dest / name)
        if not src.is_file():
            raise ValueError('unsafe attachment entry: ' + name)
        data = src.read_bytes()
        if dst.exists():
            if dst.is_symlink() or dst.read_bytes() != data:
                raise ValueError('destination differs from attachment')
        else:
            atomic(dst, data, exclusive=True)
    _restore_bundles(source, dest, manifest, provenance,
                     shard_keys(manifest, splits, shard_index, shard_count))
    restored, _ = inspect_records(dest / 'records', manifest, provenance, splits,
                                  shard_index=shard_index, shard_count=shard_count)
    return len(restored)


def merge_shards(shard_dirs, manifest_path, source_root, output, *, split_design='full-source'):
    """Verify complete partition and provenance, then exclusively copy records.

    Repeating a merge accepts only byte-identical existing records. Hashes are
    integrity checks, not authentication or evidence of semantic split review.
    """
    manifest_raw = Path(manifest_path).read_bytes()
    manifest = td._parse(manifest_raw)
    validate_teacher_manifest(manifest_raw, manifest, source_root, split_design=split_design)
    roots = [Path(x) for x in shard_dirs]
    if not roots:
        raise ValueError('no shards supplied')
    groups, common, count, splits = {}, None, None, None
    file_hashes = {}
    for root in roots:
        if root.is_symlink() or not root.is_dir():
            raise ValueError('unsafe shard directory')
        info = td._parse((root / 'shard.json').read_bytes())
        provenance = td._parse((root / 'provenance.json').read_bytes())
        if info.get('schema') != 'reno-shard-v1' or info.get('provenance_sha256') != digest(canonical(provenance)):
            raise ValueError('invalid shard provenance')
        if (root / 'manifest.json').read_bytes() != manifest_raw or provenance.get('manifest_raw_sha256') != digest(manifest_raw):
            raise ValueError('manifest bytes mismatch')
        if provenance.get('settings', {}).get('split_design', 'full-source') != split_design:
            raise ValueError('shard split design mismatch')
        i, n, s = info.get('shard_index'), info.get('shard_count'), info.get('splits')
        shard_keys(manifest, s, i, n)
        if provenance.get('settings', {}).get('shard_count') != n or provenance['settings'].get('splits') != s:
            raise ValueError('shard configuration mismatch')
        if common is None:
            common, count, splits = provenance, n, s
        if provenance != common or count != n or splits != s or i in groups:
            raise ValueError('incompatible or duplicate shards')
        present, missing = inspect_records(root / 'records', manifest, common, splits, shard_index=i, shard_count=n)
        if missing:
            raise ValueError(f'shard {i} incomplete: {len(missing)} missing')
        groups[i] = (root, present)
        for key in present:
            path = root / 'records' / key_name(key)
            file_hashes[key] = digest(path.read_bytes())
    if set(groups) != set(range(count)):
        raise ValueError('missing shard indices')
    validate_partition(manifest, splits, count)
    dest = Path(output)
    dest.mkdir(parents=True, exist_ok=True)
    records = dest / 'records'
    records.mkdir(exist_ok=True)
    for i in range(count):
        root, keys = groups[i]
        for key in keys:
            source = root / 'records' / key_name(key)
            data = source.read_bytes()
            if digest(data) != file_hashes[key]:
                raise ValueError('source record changed during merge')
            target = records / source.name
            if target.exists():
                if target.is_symlink() or digest(target.read_bytes()) != file_hashes[key]:
                    raise ValueError('existing merged record differs')
            else:
                atomic(target, data, exclusive=True)
    for i, (root, _) in groups.items():
        _restore_bundles(root, dest, manifest, common, shard_keys(manifest, splits, i, count))
    present, missing = inspect_records(records, manifest, common, splits)
    if missing or set(present) != set(file_hashes):
        raise ValueError('merged coverage mismatch')
    index = {'schema': 'reno-merged-shards-v1', 'manifest_sha256': digest(manifest_raw),
             'provenance_sha256': digest(canonical(common)), 'shard_count': count, 'splits': splits,
             'files': {key_name(k): file_hashes[k] for k in sorted(file_hashes)}}
    for name, data in (('manifest.json', manifest_raw), ('provenance.json', canonical(common) + b'\n'),
                       ('merge-index.json', canonical(index) + b'\n')):
        path = dest / name
        if path.exists():
            if path.is_symlink() or path.read_bytes() != data:
                raise ValueError('existing merge metadata differs')
        else:
            atomic(path, data, exclusive=True)
    return index


@torch.no_grad()
def prompt_embedding(pipe, prompt):
    """Frozen SD-Turbo CLIP pooled EOS vector, [1, hidden_size], float32 CPU.

    This selects CLIPTextModel.pooler_output, not a mean over token positions.
    Store and reuse this precise policy for training and evaluation.
    """
    encoded = pipe.tokenizer(prompt, padding='max_length', max_length=pipe.tokenizer.model_max_length,
                             truncation=True, return_tensors='pt')
    device = next(pipe.text_encoder.parameters()).device
    kwargs = {'input_ids': encoded.input_ids.to(device)}
    if getattr(pipe.text_encoder.config, 'use_attention_mask', False):
        kwargs['attention_mask'] = encoded.attention_mask.to(device)
    vector = pipe.text_encoder(**kwargs).pooler_output
    if vector.ndim != 2 or vector.shape[0] != 1 or not torch.isfinite(vector).all():
        raise ValueError('invalid pooled prompt embedding')
    return vector.detach().float().cpu().contiguous()


def environment():
    versions = {}
    for name in ('torch', 'torchvision', 'diffusers', 'transformers', 'tokenizers', 'accelerate',
                 'huggingface-hub', 'safetensors', 'hpsv2', 'image-reward', 'memsave-torch'):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    try:
        smi = subprocess.run(['nvidia-smi', '--query-gpu=uuid,name,memory.total,driver_version',
                              '--format=csv,noheader,nounits'], capture_output=True, text=True, check=True, timeout=10).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        smi = None
    return {'python': platform.python_version(), 'platform': platform.platform(), 'packages': versions,
            'torch_cuda': torch.version.cuda, 'gpu_name': props.name, 'vram_bytes': props.total_memory,
            'visible_gpu_count': torch.cuda.device_count(), 'nvidia_smi': smi}


def capture_generated_pair(out, manifest, provenance, key, initial_latent, embedding, pipe,
                           generate, preprocess, scores, *, device, prior_trajectories, on_point=None,
                           kind='measured', clock=None, sync=None, synthetic_trajectory=None):
    """Capture and atomically publish a complete pair, then its legacy record.

    Synthetic clocks/trajectories are solely for CPU integration tests. A completed
    bundle survives interruption before publishing the legacy record and is
    recovered on resume; incomplete temporary bundles are never treated as data.
    """
    try:
        from . import teacher_timing as timing
    except ImportError:
        import teacher_timing as timing
    out, device = Path(out), torch.device(device)
    pairs = out / 'pairs'
    pairs.mkdir(exist_ok=True)
    if pairs.is_symlink() or not pairs.is_dir():
        raise ValueError('unsafe timing bundle root')
    final = pairs / _bundle_name(key)
    if final.exists() or final.is_symlink():
        raise FileExistsError(final)
    staging = Path(tempfile.mkdtemp(prefix='.pair-', dir=out))
    def render(latent, prompt):
        input_latent = latent.to(device=device, dtype=torch.float16)
        if not torch.isfinite(input_latent).all():
            raise ValueError('nonfinite generation latent')
        generator = torch.Generator(device=device).manual_seed(2718)
        with torch.no_grad():
            return pipe.apply(latents=input_latent, prompt=prompt, generator=generator,
                              num_inference_steps=1, guidance_scale=0.0, height=512, width=512)
    def persist(result, image):
        create_record(staging, manifest, key, result, embedding, provenance)
        (staging / key_name(key)).rename(staging / 'record.json')
        paths = {'record': staging / 'record.json'}
        for name, tensor in [('initial', result.initial_latent), ('teacher', result.best_latent),
                             ('output', result.best_latent)]:
            paths[name] = staging / (name + '.npy')
            with paths[name].open('xb') as f:
                np.save(f, tensor.detach().cpu().float().numpy()[0], allow_pickle=False)
        pixels = (image.detach().float().cpu().clamp(0, 1).permute(0, 2, 3, 1).numpy()[0] * 255).round().astype('uint8')
        paths['image'] = staging / 'image.png'
        with paths['image'].open('xb') as f:
            Image.fromarray(pixels).save(f, format='PNG')
        return paths
    try:
        evidence = timing.capture_pair(manifest_path=out / 'manifest.json', provenance_path=out / 'provenance.json', key=key,
            initial_latent=initial_latent, generate=generate, preprocess=preprocess, rewards=scores,
            render=render, persist=persist, evidence_path=staging / 'timing.json', kind=kind,
            device=device, thermal_state='cold_first_trajectory' if prior_trajectories == 0 else 'warm',
            prior_trajectories=prior_trajectories, on_point=on_point, clock=clock, sync=sync,
            synthetic_trajectory=synthetic_trajectory)
        data = _validate_bundle(staging, manifest, key, provenance)
        os.rename(staging, final)
        atomic(out / 'records' / key_name(key), data, exclusive=True)
        return evidence
    finally:
        if staging.exists():
            shutil.rmtree(staging)


def run(manifest_path, source_root, input_config_path, output, *, splits=('train', 'validation'),
        mode='joint', pipeline_seed=2718, wall_seconds=3300, shard_index=0, shard_count=1,
        split_design='full-source', capture_timing=False):
    """Generate selected manifest splits; resume only matching immutable provenance.

    The cooperative deadline is checked at trajectory-point boundaries; use an
    external process watchdog for blocked CUDA calls. Existing records are never
    overwritten. Loading the dataset for mapper experiments is a separate release.
    """
    if not splits or len(set(splits)) != len(splits) or any(s not in ('train', 'validation', 'test') for s in splits):
        raise ValueError('invalid split selection')
    if type(capture_timing) is not bool:
        raise ValueError('capture_timing must be boolean')
    if mode not in ('joint', 'sequential') or type(pipeline_seed) is not int or pipeline_seed != 2718:
        raise ValueError('invalid mode or unsupported pipeline seed (adapter binds 2718)')
    if type(shard_count) is not int or not 1 <= shard_count <= 4096 or type(shard_index) is not int or not 0 <= shard_index < shard_count:
        raise ValueError('invalid shard index/count')
    if not isinstance(wall_seconds, (int, float)) or isinstance(wall_seconds, bool) or not math.isfinite(wall_seconds) or wall_seconds <= 0:
        raise ValueError('invalid deadline')
    start = time.monotonic()
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    records = out / 'records'
    records.mkdir(exist_ok=True)
    report = {'status': 'started', 'splits': list(splits), 'shard_index': shard_index, 'shard_count': shard_count, 'limitations': [
        'Full-source validation is not independent semantic review or test custody.',
        'Sequential gradient and upstream ReNO equivalence are not established.',
        'CPU FP32 noise cast to FP16 differs from upstream CUDA FP16 RNG.',
        'Cooperative timeout cannot interrupt a blocked CUDA operation.']}
    try:
        manifest_raw = Path(manifest_path).read_bytes()
        manifest = td._parse(manifest_raw)
        validate_teacher_manifest(manifest_raw, manifest, source_root, split_design=split_design)
        if split_design == 'approved-automated-bounded':
            report['limitations'].extend(BOUNDED_LIMITATIONS)
        elif split_design == 'exploratory-scale':
            report['limitations'].extend(EXPLORATORY_SCALE_LIMITATIONS)
        validate_partition(manifest, splits, shard_count)
        if time.monotonic() - start >= wall_seconds:
            raise CooperativeDeadline('cooperative wall deadline reached during source validation')
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA required')
        if capture_timing:
            os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
            if os.environ['CUBLAS_WORKSPACE_CONFIG'] not in (':4096:8', ':16:8'):
                raise ValueError('invalid deterministic CUDA workspace')
            if torch.cuda.is_initialized():
                raise RuntimeError('timing requires deterministic workspace configured before CUDA initialization')
            torch.use_deterministic_algorithms(True, warn_only=True)
        config_raw = Path(input_config_path).read_bytes()
        inputs = td._parse(config_raw)
        hw = environment()
        code = {p.name: digest(p.read_bytes()) for p in sorted(Path(__file__).parent.glob('*.py'))}
        provenance = {'manifest_raw_sha256': digest(manifest_raw), 'model_revisions': inputs['revisions'],
                      'input_configuration': {k: v for k, v in inputs.items() if k not in ('checkout', 'roots')},
                      'model_hashes': inputs['hashes'], 'source_sha256': code,
                      'environment': {k: hw[k] for k in ('python', 'platform', 'packages', 'torch_cuda', 'gpu_name', 'vram_bytes')},
                      'settings': {'splits': list(splits), 'mode': mode, 'pipeline_seed': pipeline_seed,
                                   'split_design': split_design,
                                   'split_limitations': (
                                       list(BOUNDED_LIMITATIONS) if split_design == 'approved-automated-bounded'
                                       else list(EXPLORATORY_SCALE_LIMITATIONS) if split_design == 'exploratory-scale'
                                       else []),
                                   'initial_noise': 'CPU torch.randn float32 seeded by manifest uint64; cast CUDA float16',
                                   'embedding': 'SD-Turbo CLIPTextModel pooler_output, max_length padding/truncation',
                                   'shard_count': shard_count, 'sharding': 'sha256-canonical-json-key-mod-v1',
                                   'reward_weights': dict(REWARD_WEIGHTS), 'points': 50, 'updates': 49,
                                   'guidance_scale': 0.0, 'steps': 1, 'resolution': 512}}
        if capture_timing:
            provenance['settings']['timing_capture'] = {'schema': 'teacher-pair-timing-v1',
                'deterministic_algorithms': True, 'cublas_workspace_config': os.environ['CUBLAS_WORKSPACE_CONFIG'],
                'render': 'heldout convention: seeded 2718, fp16 input, one step, unguided, 512'}
        identity = out / 'provenance.json'
        saved_manifest = out / 'manifest.json'
        if identity.exists() and td._parse(identity.read_bytes()) != provenance:
            raise ValueError('resume provenance differs')
        if saved_manifest.exists() and saved_manifest.read_bytes() != manifest_raw:
            raise ValueError('resume manifest differs')
        if not identity.exists():
            atomic_json(identity, provenance, exclusive=True)
        if not saved_manifest.exists():
            atomic(saved_manifest, manifest_raw, exclusive=True)
        shard_info = {'schema': 'reno-shard-v1', 'shard_index': shard_index, 'shard_count': shard_count,
                      'splits': list(splits), 'provenance_sha256': digest(canonical(provenance))}
        shard_path = out / 'shard.json'
        if shard_path.exists():
            if td._parse(shard_path.read_bytes()) != shard_info:
                raise ValueError('resume shard identity differs')
        else:
            atomic_json(shard_path, shard_info, exclusive=True)
        _restore_bundles(out, out, manifest, provenance, shard_keys(manifest, splits, shard_index, shard_count))
        present, missing = inspect_records(records, manifest, provenance, splits, shard_index=shard_index, shard_count=shard_count)
        report.update(present=len(present), missing=len(missing), hardware=hw, phase='loading')
        atomic_json(out / 'status.json', report)
        if not missing:
            report.update(status='complete', phase='complete')
            return report
        if time.monotonic() - start >= wall_seconds:
            raise CooperativeDeadline('cooperative wall deadline reached before model loading')
        try:
            from .reno_kaggle_diagnostic import load_objects
        except ImportError:
            from reno_kaggle_diagnostic import load_objects
        pipe, generate, preprocess, scores = load_objects(inputs['checkout'], inputs['roots'], inputs['revisions'], inputs['hashes'])
        if time.monotonic() - start >= wall_seconds:
            raise CooperativeDeadline('cooperative wall deadline reached after model loading')
        rows = td.expected_records(manifest)
        prior_embeddings = {}
        for prior_key in present:
            if prior_key[0] not in prior_embeddings:
                tensors, _ = read_record(records / key_name(prior_key), manifest, prior_key, provenance)
                prior_embeddings[prior_key[0]] = tensors['prompt_embedding']
        cache = {}
        session_trajectories = 0
        for key in missing:
            if time.monotonic() - start >= wall_seconds:
                raise CooperativeDeadline('cooperative wall deadline reached before pair')
            row = rows[key]
            report.pop('current_point', None)
            report.update(phase='trajectory', current={'prompt_id': key[0], 'seed': key[1], 'split': row['split']})
            atomic_json(out / 'status.json', report)
            if key[0] not in cache:
                cache[key[0]] = prompt_embedding(pipe, row['prompt'])
                if key[0] in prior_embeddings and not torch.equal(cache[key[0]], prior_embeddings[key[0]]):
                    raise ValueError('resumed prompt embedding differs from existing record')
            z = torch.randn((1, 4, 64, 64), generator=torch.Generator(device='cpu').manual_seed(int(key[1])), dtype=torch.float32).to('cuda', dtype=torch.float16)
            def on_point(snapshot):
                row_data = snapshot['row']
                # Save evidence after every completed point. No optimizer state; restart this pair on resume.
                partial = {'record': row, 'row': row_data, 'updates': snapshot['updates'], 'best_index': snapshot['best_index']}
                evidence = save_tensors({name: snapshot[name].float().contiguous() for name in
                    ('initial_latent', 'current_latent_after_update', 'best_latent')})
                partial['tensors_sha256'] = digest(evidence)
                partial['tensors_base64'] = base64.b64encode(evidence).decode()
                atomic_json(out / 'partial.json', partial)
                report['current_point'] = row_data['index']
                report['elapsed_seconds'] = time.monotonic() - start
                atomic_json(out / 'status.json', report)
                if time.monotonic() - start >= wall_seconds:
                    raise CooperativeDeadline('cooperative wall deadline reached after point')
            if capture_timing:
                capture_generated_pair(out, manifest, provenance, key, z, cache[key[0]], pipe,
                                       generate, preprocess, scores,
                                       device=torch.device('cuda', torch.cuda.current_device()),
                                       prior_trajectories=session_trajectories, on_point=on_point)
                session_trajectories += 1
            else:
                result = run_trajectory(z, row['prompt'], generate, preprocess, scores, mode=mode, on_point=on_point,
                                        n_points=int(provenance.get('settings', {}).get('points', 50)))
                create_record(records, manifest, key, result, cache[key[0]], provenance)
            report['present'] += 1
            report['missing'] -= 1
            report.pop('current', None)
            report.pop('current_point', None)
            atomic_json(out / 'status.json', report)
        report.update(status='complete', phase='complete')
        return report
    except CooperativeDeadline as exc:
        report.update(status='interrupted', reason='cooperative_deadline', error=str(exc))
        return report
    except BaseException as exc:
        report.update(status='failed', error_type=type(exc).__name__, error=str(exc))
        atomic(out / 'traceback.txt', traceback.format_exc().encode())
        raise
    finally:
        report['elapsed_seconds'] = time.monotonic() - start
        if torch.cuda.is_available():
            report['peak_allocated_bytes'] = torch.cuda.max_memory_allocated()
            report['peak_reserved_bytes'] = torch.cuda.max_memory_reserved()
        atomic_json(out / 'status.json', report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', required=True)
    parser.add_argument('--source', required=True)
    parser.add_argument('--split-design', choices=('full-source', 'approved-automated-bounded', 'exploratory-scale'), default='full-source',
                        help='explicit bounded design opt-in; does not imply a sealed holdout')
    parser.add_argument('--inputs', help='runtime model input config (required for generation)')
    parser.add_argument('--merge-shards', nargs='+', help='merge completed shard dataset directories instead of generating')
    parser.add_argument('--output', required=True)
    parser.add_argument('--splits', nargs='+', choices=('train', 'validation', 'test'), default=['train', 'validation'])
    parser.add_argument('--mode', choices=('joint', 'sequential'), default='joint')
    parser.add_argument('--capture-timing', action='store_true', help='capture new synchronized timings and paired render artifacts')
    parser.add_argument('--wall-seconds', type=float, default=3300)
    parser.add_argument('--shard-index', type=int, default=0)
    parser.add_argument('--shard-count', type=int, default=1)
    args = parser.parse_args()
    if args.merge_shards:
        merge_shards(args.merge_shards, args.manifest, args.source, args.output, split_design=args.split_design)
    else:
        if not args.inputs:
            parser.error('--inputs is required for generation')
        run(args.manifest, args.source, args.inputs, args.output, splits=tuple(args.splits), mode=args.mode,
            wall_seconds=args.wall_seconds, shard_index=args.shard_index, shard_count=args.shard_count,
            split_design=args.split_design, capture_timing=args.capture_timing)


if __name__ == '__main__':
    main()
