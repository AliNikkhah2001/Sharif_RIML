"""Path 4: matched M1 geometry ablations on train/validation exports only.

All reported numbers are latent-space diagnostics, not image quality findings.
No held-out test inputs are accepted. Supplier provenance is not independently
verified; checkpoint selection uses validation only. Trusted checkpoints only.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import platform
import random
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

from .mapper_sweep import digest, load_fixture, load_real_export, read_json, revision, write_json
from .mapper_training import TrainingConfig, _check_data, _fingerprint
from .production_mappers import MapperConfig, create_mapper


def project(delta, radius):
    """Project each correction onto the original-unit L2 ball, including zero."""
    if not math.isfinite(radius) or radius < 0:
        raise ValueError('radius must be nonnegative and finite')
    norms = delta.flatten(1).norm(dim=1)
    factor = (radius / norms.clamp_min(torch.finfo(delta.dtype).tiny)).clamp(max=1)
    return delta * factor.view(-1, 1, 1, 1)


def predict(model, z, text, scale, radius=None):
    if isinstance(scale, bool) or not isinstance(scale, (int, float)) or not math.isfinite(scale) or scale < 0:
        raise ValueError('scale must be finite and nonnegative')
    # Scale BEFORE projection: the final correction is always bounded.
    delta = scale * (model.net(z, text) * model.delta_std + model.delta_mean)
    if radius is not None:
        delta = project(delta, radius)
    return z + delta


def geometry_loss(model, z, text, target, radial_weight, radius):
    mapped = predict(model, z, text, 1.0, radius)
    # Same train-only delta standard deviation and loss scaling as M1.
    mse = ((mapped - target) / model.delta_std).square().mean()
    d = z[0].numel()
    radial = ((mapped.flatten(1).norm(dim=1) - target.flatten(1).norm(dim=1)) / model.delta_std).square().mean() / d
    return mse + radial_weight * radial, mse, radial


def pearson(x, y):
    x, y = x.double().flatten(), y.double().flatten()
    if x.numel() < 2:
        return None
    x, y = x - x.mean(), y - y.mean()
    denominator = x.norm() * y.norm()
    if denominator <= 1e-12:
        return None
    return float((x @ y / denominator).clamp(-1, 1))


def diagnostics(z, target, mapped, prompt_ids):
    """Record- and prompt-weighted original-unit metrics; undefined cosine is null."""
    z, target, mapped = (x.detach().cpu().double() for x in (z, target, mapped))
    pred, truth = mapped - z, target - z
    pf, tf = pred.flatten(1), truth.flatten(1)
    pnorm, tnorm = pf.norm(dim=1), tf.norm(dim=1)
    valid = (pnorm > 1e-12) & (tnorm > 1e-12)
    cos = torch.zeros_like(pnorm)
    cos[valid] = (pf[valid] * tf[valid]).sum(dim=1) / (pnorm[valid] * tnorm[valid])
    mse = (mapped - target).flatten(1).square().mean(dim=1)
    zn, tn, mn = (x.flatten(1).norm(dim=1) for x in (z, target, mapped))
    radial = (mn - tn).abs()
    groups = {}
    for i, key in enumerate(prompt_ids):
        groups.setdefault(key, []).append(i)
    if len(prompt_ids) != len(z) or not groups:
        raise ValueError('prompt identifiers must match nonempty data')
    group_mse = [float(mse[idx].mean()) for idx in groups.values()]
    # Channel correlations aggregate examples and spatial coordinates; not Gaussianity tests.
    channels = mapped.permute(1, 0, 2, 3).reshape(mapped.shape[1], -1)
    channel_correlations = [[pearson(channels[i], channels[j]) for j in range(len(channels))] for i in range(len(channels))]
    return {'records': len(z), 'prompts': len(groups), 'mse_record_mean': float(mse.mean()),
            'mse_prompt_mean': sum(group_mse) / len(group_mse),
            'prompt_mse': {str(k): float(mse[idx].mean()) for k, idx in groups.items()},
            'radial_absolute_error_mean': float(radial.mean()),
            'correction_norm_mean': float(pnorm.mean()), 'correction_norm_max': float(pnorm.max()),
            'teacher_correction_norm_mean': float(tnorm.mean()),
            'correction_cosine_mean': float(cos[valid].mean()) if valid.any() else None,
            'correction_cosine_undefined': int((~valid).sum()),
            'input_target_norm_pearson': pearson(zn, tn),
            'mapped_target_norm_pearson': pearson(mn, tn),
            'input_mapped_norm_pearson': pearson(zn, mn),
            'channel_mean': [float(x) for x in channels.mean(dim=1)],
            'channel_std': [float(x) for x in channels.std(dim=1, unbiased=False)],
            'channel_correlation': channel_correlations}


def validate_config(c):
    required = {'schema', 'model', 'training', 'epochs', 'wall_seconds_cap', 'radial_weight', 'trust_quantile', 'scales', 'branch'}
    if not required <= set(c) or set(c) - required - {'inference_quantiles', 'projection_training'} or c['schema'] != 'path4-v1':
        raise ValueError('invalid path4 config fields/schema')
    model, training = MapperConfig(**c['model']), TrainingConfig(**c['training'])
    if model.kind != 'm1' or model.routing_blocks or model.no_prompt:
        raise ValueError('path4 requires pooled prompted M1')
    if c['branch'] not in ('baseline', 'radial', 'trust', 'combined'):
        raise ValueError('invalid branch')
    weight, q = c['radial_weight'], c['trust_quantile']
    for v in (weight, q, c['wall_seconds_cap']):
        if isinstance(v, bool) or not isinstance(v, (float, int)) or not math.isfinite(v):
            raise ValueError('numeric configuration must be finite')
    if weight < 0 or not 0 <= q <= 1 or c['wall_seconds_cap'] <= 0:
        raise ValueError('invalid geometry or time cap')
    if type(c['epochs']) is not int or c['epochs'] < 1:
        raise ValueError('epochs must be positive')
    quantiles = c.get('inference_quantiles', [])
    if not isinstance(quantiles, list) or any(isinstance(q, bool) or not isinstance(q, (float, int)) or not math.isfinite(q) or not 0 <= q <= 1 for q in quantiles) or len(set(quantiles)) != len(quantiles):
        raise ValueError('inference quantiles must be unique values between 0 and 1')
    if type(c.get('projection_training', True)) is not bool:
        raise ValueError('projection_training must be boolean')
    scales = c['scales']
    if not isinstance(scales, list) or not scales or any(isinstance(x, bool) or not isinstance(x, (float, int)) or not math.isfinite(x) or x < 0 for x in scales) or len(set(scales)) != len(scales):
        raise ValueError('scales must be unique finite nonnegative values')
    return model, training


def _atomic_torch_save(payload, path):
    """Publish one complete checkpoint, retaining the previous file on failure."""
    path = Path(path)
    fd, temporary = tempfile.mkstemp(prefix='.checkpoint-', dir=path.parent)
    try:
        with os.fdopen(fd, 'wb') as stream:
            torch.save(payload, stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def run(config, data, provenance, prompt_ids, output, *, device='cpu', config_sha256=None, resume=False):
    """Train with an atomic checkpoint after each update, or resume the same run.

    Resume accepts only trusted checkpoints from the same output directory. The
    wall cap is per invocation; it does not cover validation or checkpoint I/O.
    Data and prompt IDs must remain immutable while this function runs.
    """
    model_cfg, train_cfg = validate_config(config)
    if set(data) != {'train', 'validation'} or provenance.get('kind') not in ('synthetic_fixture_not_research', 'real_teacher_export_supplier_declared'):
        raise ValueError('only validated train and validation exports accepted')
    for split in ('train', 'validation'):
        _check_data(data[split], model_cfg)
    if data['train'][0].shape[1:] != data['validation'][0].shape[1:] or data['train'][1].shape[1:] != data['validation'][1].shape[1:]:
        raise ValueError('split shapes differ')
    if len(prompt_ids) != len(data['validation'][0]):
        raise ValueError('validation prompt identifiers do not match')
    dev = torch.device(device)
    if dev.type not in ('cpu', 'cuda') or (dev.type == 'cuda' and not torch.cuda.is_available()):
        raise ValueError('requested device unavailable')
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    if dev.type == 'cuda' and os.environ['CUBLAS_WORKSPACE_CONFIG'] not in (':4096:8', ':16:8'):
        raise ValueError('invalid CUBLAS_WORKSPACE_CONFIG')
    torch.use_deterministic_algorithms(True, warn_only=True)
    if dev.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(dev)
    root = Path(output)
    if resume:
        if not root.is_dir() or not (root / 'last.pt').is_file():
            raise ValueError('resume requires an existing output directory with last.pt')
    else:
        root.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    zt, tt, yt = data['train']
    delta = yt.double() - zt.double()
    mean, std = float(delta.mean()), max(float(delta.std(unbiased=False)), 1e-6)
    radius = float(torch.quantile(delta.flatten(1).norm(dim=1), config['trust_quantile']))
    use_radius = radius if config['branch'] in ('trust', 'combined') else None
    radial_weight = config['radial_weight'] if config['branch'] in ('radial', 'combined') else 0.0
    inference_radii = {str(q): float(torch.quantile(delta.flatten(1).norm(dim=1), q)) for q in config.get('inference_quantiles', [])}
    training_radius = use_radius if config.get('projection_training', True) else None
    model = create_mapper(model_cfg, train_cfg.seed).to(dev)
    model.set_normalization(mean, std)
    optimizer = torch.optim.AdamW(model.parameters(), lr=train_cfg.learning_rate, weight_decay=train_cfg.weight_decay)
    rng = torch.Generator(device='cpu').manual_seed(train_cfg.seed + 1)
    source_names = ('path4_geometry.py', 'mapper_sweep.py', 'mapper_training.py', 'production_mappers.py', 'teacher_dataset.py', 't2i_prompt_manifest.py')
    hardware = {'device': str(dev), 'python': platform.python_version(), 'platform': platform.platform(), 'torch': str(torch.__version__),
                'cuda_runtime': torch.version.cuda, 'gpu_name': torch.cuda.get_device_name(dev) if dev.type == 'cuda' else None,
                'gpu_total_bytes': torch.cuda.get_device_properties(dev).total_memory if dev.type == 'cuda' else None}
    if any(not isinstance(identifier, str) or not identifier for identifier in prompt_ids):
        raise ValueError('validation prompt identifiers must be nonempty strings')
    prompt_hash = hashlib.sha256(json.dumps(list(prompt_ids), ensure_ascii=False, separators=(',', ':')).encode()).hexdigest()
    hardware['cpu_threads'] = torch.get_num_threads()
    hardware['interop_threads'] = torch.get_num_interop_threads()
    hardware['numpy'] = np.__version__
    hardware['cudnn'] = torch.backends.cudnn.version()
    hardware['float32_matmul_precision'] = torch.get_float32_matmul_precision()
    hardware['cudnn_allow_tf32'] = torch.backends.cudnn.allow_tf32
    hardware['cudnn_benchmark'] = torch.backends.cudnn.benchmark
    metadata = {'config': config, 'config_sha256': config_sha256, 'provenance': provenance,
                'revision': revision(), 'source_sha256': {n: digest(Path(__file__).with_name(n)) for n in source_names},
                'train_tensor_sha256': _fingerprint(data['train']), 'validation_tensor_sha256': _fingerprint(data['validation']),
                'validation_prompt_ids_sha256': prompt_hash,
                'hardware': hardware, 'normalization': {'mean': mean, 'std': std}, 'train_only_radius': radius,
                'applied_radius': use_radius, 'training_radius': training_radius, 'inference_radii': inference_radii, 'effective_radial_weight': radial_weight,
                'deterministic_algorithms': True, 'cublas_workspace_config': os.environ['CUBLAS_WORKSPACE_CONFIG'],
                'selection': 'minimum validation record MSE at scale 1; first epoch wins ties; scale comparisons descriptive only',
                'limitations': 'no image metrics; no test access; semantic leakage and custody require independent review; cooperative wall cap'}
    zv, tv, yv = data['validation']

    @torch.no_grad()
    def map_validation(scale, radius=use_radius):
        model.eval()
        outputs = []
        for i in range(0, len(zv), train_cfg.batch_size):
            outputs.append(predict(model, zv[i:i+train_cfg.batch_size].to(dev), tv[i:i+train_cfg.batch_size].to(dev), scale, radius).cpu())
        return torch.cat(outputs)

    history, best, best_payload = [], math.inf, None
    epoch, step, cursor, order, losses = 0, 0, 0, None, []
    prior_elapsed = 0.0
    if resume:
        saved = torch.load(root / 'last.pt', map_location='cpu', weights_only=True)
        if saved.get('format_version') != 2 or saved.get('checkpoint_kind') != 'path4-resume':
            raise ValueError('unsupported resume checkpoint; legacy checkpoints cannot be resumed')
        old = saved['metadata']
        for key in ('config', 'config_sha256', 'provenance', 'source_sha256', 'train_tensor_sha256',
                    'validation_tensor_sha256', 'validation_prompt_ids_sha256', 'hardware', 'normalization',
                    'train_only_radius', 'applied_radius', 'training_radius', 'inference_radii',
                    'effective_radial_weight', 'deterministic_algorithms', 'cublas_workspace_config', 'selection'):
            if old[key] != metadata[key]:
                raise ValueError(f'resume mismatch: {key}')
        metadata = old
        model.load_state_dict(saved['model'])
        optimizer.load_state_dict(saved['optimizer'])
        rng.set_state(saved['shuffle_rng'])
        random.setstate(saved['python_rng'])
        np_state = saved['numpy_rng']
        np.random.set_state((np_state['name'], np.asarray(np_state['keys'], dtype=np.uint32),
                             np_state['position'], np_state['has_gauss'], np_state['cached_gaussian']))
        torch.set_rng_state(saved['torch_cpu_rng'])
        if dev.type == 'cuda':
            if len(saved['torch_cuda_rng']) != torch.cuda.device_count():
                raise ValueError('resume mismatch: CUDA device count')
            torch.cuda.set_rng_state_all(saved['torch_cuda_rng'])
        epoch, step, cursor, order = saved['epoch'], saved['step'], saved['cursor'], saved['permutation']
        losses, history = saved['losses'], saved['history']
        best = saved['best'] if saved['best'] is not None else math.inf
        best_payload = saved['best_payload']
        prior_elapsed = saved['elapsed_seconds']
    # run.json is derived from the authoritative checkpoint on resume.
    write_json(root / 'run.json', metadata)

    def checkpoint():
        np_state = np.random.get_state()
        payload = {'format_version': 2, 'checkpoint_kind': 'path4-resume', 'model': model.state_dict(),
                   'optimizer': optimizer.state_dict(), 'epoch': epoch, 'step': step, 'cursor': cursor,
                   'permutation': order, 'losses': losses, 'history': history,
                   'best': best if math.isfinite(best) else None, 'best_payload': best_payload,
                   'shuffle_rng': rng.get_state(), 'torch_cpu_rng': torch.get_rng_state(),
                   'python_rng': random.getstate(),
                   'numpy_rng': {'name': np_state[0], 'keys': np_state[1].tolist(), 'position': np_state[2],
                                 'has_gauss': np_state[3], 'cached_gaussian': np_state[4]},
                   'torch_cuda_rng': torch.cuda.get_rng_state_all() if dev.type == 'cuda' else [],
                   'metadata': metadata, 'elapsed_seconds': prior_elapsed + time.monotonic() - start}
        _atomic_torch_save(payload, root / 'last.pt')

    def publish_best():
        if best_payload is not None:
            _atomic_torch_save(best_payload, root / 'best.pt')
            return digest(root / 'best.pt')
        return None

    best_sha, status = None, 'running'
    # last.pt is the authoritative transaction, including the selected model.
    # Rebuild derived artifacts after a crash between their individual writes.
    if not resume:
        checkpoint()
    best_sha = publish_best()
    try:
        while epoch < config['epochs']:
            model.train()
            if order is None:
                order = torch.randperm(len(zt), generator=rng)
                cursor, losses = 0, []
            while cursor < len(order):
                if time.monotonic() - start >= config['wall_seconds_cap']:
                    raise TimeoutError('cooperative wall cap')
                idx = order[cursor:cursor+train_cfg.batch_size]
                z, text, target = (x[idx].to(dev) for x in (zt, tt, yt))
                optimizer.zero_grad(set_to_none=True)
                loss, mse, radial = geometry_loss(model, z, text, target, radial_weight, training_radius)
                if not torch.isfinite(loss):
                    raise FloatingPointError('nonfinite loss')
                loss.backward()
                if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()):
                    raise FloatingPointError('nonfinite gradient')
                optimizer.step()
                step += 1
                cursor += len(idx)
                losses.append([float(loss.detach()), float(mse.detach()), float(radial.detach())])
                checkpoint()
                write_json(root / 'metrics.json', {'status': 'running', 'epochs': history,
                           'step': step, 'current_epoch': epoch + 1, 'cursor': cursor, 'epoch_records': len(zt)})
            validation = diagnostics(zv, yv, map_validation(1.0), prompt_ids)
            val = validation['mse_record_mean']
            row = {'epoch': epoch + 1, 'step': step, 'train_batch_mean': [sum(a[j] for a in losses)/len(losses) for j in range(3)],
                   'validation': validation, 'elapsed_seconds': prior_elapsed + time.monotonic() - start}
            history.append(row)
            epoch += 1
            if val < best:
                best = val
                best_payload = copy.deepcopy({'format_version': 1, 'model': model.state_dict(),
                            'optimizer': optimizer.state_dict(), 'epoch': epoch, 'step': step,
                            'shuffle_rng': rng.get_state(), 'metadata': metadata})
            cursor, order, losses = 0, None, []
            checkpoint()
            best_sha = publish_best()
        status = 'complete'
    except TimeoutError:
        status = 'time_cap_reached'
    except BaseException:
        status = 'failed'
        raise
    finally:
        if dev.type == 'cuda':
            torch.cuda.synchronize(dev)
        # Report durable progress, not an update interrupted before publication.
        durable = torch.load(root / 'last.pt', map_location='cpu', weights_only=True)
        durable_epoch = durable['epoch']
        write_json(root / 'metrics.json', {'status': status, 'epochs': durable['history'], 'best_checkpoint_sha256': best_sha,
                   'step': durable['step'], 'current_epoch': durable_epoch + 1 if durable_epoch < config['epochs'] else None,
                   'cursor': durable['cursor'], 'epoch_records': len(zt),
                   'elapsed_seconds': prior_elapsed + time.monotonic() - start,
                   'peak_torch_allocated_bytes': torch.cuda.max_memory_allocated(dev) if dev.type == 'cuda' else None,
                   'peak_torch_reserved_bytes': torch.cuda.max_memory_reserved(dev) if dev.type == 'cuda' else None,
                   'external_gpu_peak': 'not measured', 'label': provenance['kind']})
    if best_sha:
        payload = torch.load(root / 'best.pt', map_location=dev, weights_only=True)
        model.load_state_dict(payload['model'])
        results = {'identity': diagnostics(zv, yv, zv, prompt_ids),
                   'teacher_oracle_reference': diagnostics(zv, yv, yv, prompt_ids),
                   'scales': {str(s): diagnostics(zv, yv, map_validation(s), prompt_ids) for s in config['scales']},
                   'inference_radius_sweep': {q: {'radius': r, 'metrics': diagnostics(zv, yv, map_validation(1.0, r), prompt_ids)} for q, r in inference_radii.items()},
                   'inference_no_projection': diagnostics(zv, yv, map_validation(1.0, None), prompt_ids),
                   'best_checkpoint_sha256': best_sha, 'selection': metadata['selection'],
                   'label': provenance['kind'], 'note': 'validation only; no automatic scale or branch promotion'}
        write_json(root / 'validation.json', results)
    return {'status': status, 'best_checkpoint_sha256': best_sha, 'completed_epochs': len(history),
            'step': step, 'cursor': cursor, 'label': provenance['kind']}


def load_checkpoint(path, *, device='cpu'):
    """Load a trusted checkpoint for target-free mapping with recorded radius."""
    payload = torch.load(Path(path), map_location=device, weights_only=True)
    if payload.get('format_version') != 1:
        raise ValueError('unsupported checkpoint')
    metadata = payload['metadata']
    config, _ = validate_config(metadata['config'])
    model = create_mapper(config).to(device)
    model.load_state_dict(payload['model'])
    return model.eval(), metadata['applied_radius'], metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=('synthetic-fixture', 'real'), required=True)
    parser.add_argument('--data', required=True)
    parser.add_argument('--config', required=True)
    parser.add_argument('--output', required=True, help='new output directory, or existing run with --resume')
    parser.add_argument('--resume', action='store_true', help='resume the trusted last.pt in the existing output directory')
    parser.add_argument('--branch', choices=('baseline', 'radial', 'trust', 'combined'), help='predeclared ablation branch')
    parser.add_argument('--radial-weight', type=float, help='predeclared radial loss weight')
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    args = parser.parse_args()
    config = read_json(args.config)
    if args.branch:
        config['branch'] = args.branch
    if args.radial_weight is not None:
        config['radial_weight'] = args.radial_weight
    data, provenance = (load_fixture(args.data) if args.mode == 'synthetic-fixture' else load_real_export(args.data))
    manifest_path = Path(args.data) / 'manifest.json'
    if digest(manifest_path) != provenance['manifest_sha256']:
        raise ValueError('manifest changed after loading')
    manifest = read_json(manifest_path)
    if any(not isinstance(row.get('group_id'), str) or not row['group_id'] for row in manifest['prompts']):
        raise ValueError('all train/validation prompts require group_id')
    ids = [row['id'] for row in manifest['prompts'] if row['split'] == 'validation' for _ in row['noise_seeds']]
    print(json.dumps(run(config, data, provenance, ids, args.output, device=args.device,
                         config_sha256=digest(args.config), resume=args.resume), sort_keys=True))


if __name__ == '__main__':
    main()
