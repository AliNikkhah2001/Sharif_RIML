"""Path 4: matched M1 geometry ablations on train/validation exports only.

All reported numbers are latent-space diagnostics, not image quality findings.
No held-out test inputs are accepted. Supplier provenance is not independently
verified; checkpoint selection uses validation only. Trusted checkpoints only.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import platform
import time
from pathlib import Path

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


def run(config, data, provenance, prompt_ids, output, *, device='cpu', config_sha256=None):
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
    torch.use_deterministic_algorithms(True)
    if dev.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(dev)
    root = Path(output)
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
    metadata = {'config': config, 'config_sha256': config_sha256, 'provenance': provenance,
                'revision': revision(), 'source_sha256': {n: digest(Path(__file__).with_name(n)) for n in source_names},
                'train_tensor_sha256': _fingerprint(data['train']), 'validation_tensor_sha256': _fingerprint(data['validation']),
                'hardware': hardware, 'normalization': {'mean': mean, 'std': std}, 'train_only_radius': radius,
                'applied_radius': use_radius, 'training_radius': training_radius, 'inference_radii': inference_radii, 'effective_radial_weight': radial_weight,
                'deterministic_algorithms': True, 'cublas_workspace_config': os.environ['CUBLAS_WORKSPACE_CONFIG'],
                'selection': 'minimum validation record MSE at scale 1; first epoch wins ties; scale comparisons descriptive only',
                'limitations': 'no image metrics; no test access; semantic leakage and custody require independent review; cooperative wall cap'}
    write_json(root / 'run.json', metadata)
    zv, tv, yv = data['validation']

    @torch.no_grad()
    def map_validation(scale, radius=use_radius):
        model.eval()
        outputs = []
        for i in range(0, len(zv), train_cfg.batch_size):
            outputs.append(predict(model, zv[i:i+train_cfg.batch_size].to(dev), tv[i:i+train_cfg.batch_size].to(dev), scale, radius).cpu())
        return torch.cat(outputs)

    history, best, best_sha, status, step = [], math.inf, None, 'complete', 0
    try:
        for epoch in range(config['epochs']):
            model.train()
            order = torch.randperm(len(zt), generator=rng)
            losses = []
            for i in range(0, len(order), train_cfg.batch_size):
                if time.monotonic() - start >= config['wall_seconds_cap']:
                    raise TimeoutError('cooperative wall cap')
                idx = order[i:i+train_cfg.batch_size]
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
                losses.append([float(loss.detach()), float(mse.detach()), float(radial.detach())])
            validation = diagnostics(zv, yv, map_validation(1.0), prompt_ids)
            val = validation['mse_record_mean']
            row = {'epoch': epoch + 1, 'step': step, 'train_batch_mean': [sum(a[j] for a in losses)/len(losses) for j in range(3)],
                   'validation': validation, 'elapsed_seconds': time.monotonic() - start}
            history.append(row)
            payload = {'format_version': 1, 'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
                       'epoch': epoch + 1, 'step': step, 'shuffle_rng': rng.get_state(), 'metadata': metadata}
            torch.save(payload, root / 'last.pt')
            if val < best:
                best = val
                torch.save(payload, root / 'best.pt')
                best_sha = digest(root / 'best.pt')
            write_json(root / 'metrics.json', {'status': 'running', 'epochs': history})
    except TimeoutError:
        status = 'time_cap_reached'
    except Exception:
        status = 'failed'
        raise
    finally:
        if dev.type == 'cuda':
            torch.cuda.synchronize(dev)
        write_json(root / 'metrics.json', {'status': status, 'epochs': history, 'best_checkpoint_sha256': best_sha,
                   'elapsed_seconds': time.monotonic() - start,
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
    return {'status': status, 'best_checkpoint_sha256': best_sha, 'completed_epochs': len(history), 'label': provenance['kind']}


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
    parser.add_argument('--output', required=True, help='new output directory')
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
    print(json.dumps(run(config, data, provenance, ids, args.output, device=args.device, config_sha256=digest(args.config)), sort_keys=True))


if __name__ == '__main__':
    main()
