"""Validation-only inference sensitivity for a completed original mapper trial.

This does not select a checkpoint, open test data, generate images or claim real
teacher authenticity. Per-pair RNG is shared across M3 step counts; timings are
mapper-only, single-example wall times including synchronization and Python.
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

from . import mapper_sweep as sweep
from .mapper_sampling import map_individually
from .mapper_training import _check_data, _fingerprint, load_mapper


def run(data_dir, run_dir, output, *, mode='real', device='cpu', seed=1234):
    if mode not in ('real', 'synthetic-fixture'):
        raise ValueError('invalid data mode')
    if type(seed) is not int or not 0 <= seed < 2**63:
        raise ValueError('invalid sampling seed')
    dev = torch.device(device)
    if dev.type not in ('cpu', 'cuda') or (dev.type == 'cuda' and not torch.cuda.is_available()):
        raise ValueError('device must be available CPU or CUDA')
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    if dev.type == 'cuda' and os.environ['CUBLAS_WORKSPACE_CONFIG'] not in (':4096:8', ':16:8'):
        raise ValueError('invalid deterministic CUDA workspace')
    torch.use_deterministic_algorithms(True, warn_only=True)
    data, provenance = (sweep.load_real_export(data_dir) if mode == 'real' else sweep.load_fixture(data_dir))
    root = Path(run_dir)
    config, metrics = sweep.read_json(root / 'config.json'), sweep.read_json(root / 'metrics.json')
    if metrics.get('status') != 'complete' or metrics.get('best_validation_mse') is None:
        raise ValueError('completed trial and validation-selected checkpoint required')
    if config.get('provenance') != provenance:
        raise ValueError('training data provenance differs')
    trial, model_config, training_config = sweep.trial_spec(config['matrix'], config['trial_index'])
    if trial != config['trial']:
        raise ValueError('trial configuration differs')
    checkpoint = root / 'best.pt'
    before = sweep.digest(checkpoint)
    if before != metrics.get('best_checkpoint_sha256'):
        raise ValueError('checkpoint hash does not match selected trial')
    payload = torch.load(checkpoint, map_location='cpu', weights_only=True)
    if sweep.digest(checkpoint) != before:
        raise ValueError('checkpoint changed during load')
    if (payload.get('model_config') != trial['model'] and
            payload.get('model_config') != vars(model_config)):
        raise ValueError('checkpoint model differs from trial')
    if payload.get('training_config') != vars(training_config):
        raise ValueError('checkpoint training configuration differs')
    if payload.get('data_hash') != _fingerprint(data['train']) or payload.get('metadata', {}).get('provenance') != provenance:
        raise ValueError('checkpoint training data or provenance differs')
    history = metrics.get('epochs', [])
    if not history or not all(math.isfinite(row['validation_mse']) for row in history):
        raise ValueError('invalid validation history')
    best_row = min(history, key=lambda row: row['validation_mse'])
    if best_row['validation_mse'] != metrics['best_validation_mse'] or payload.get('epoch') != best_row['epoch']:
        raise ValueError('checkpoint does not match selected validation epoch')
    if model_config.kind == 'm3' and model_config.diffusion_steps < 8:
        raise ValueError('M3 diffusion schedule must support 1/2/4/8 steps')
    _check_data(data['validation'], model_config)
    if dev.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(dev)
    model = load_mapper(checkpoint, device=dev)
    if sweep.digest(checkpoint) != before:
        raise ValueError('checkpoint changed during model load')
    manifest = sweep.read_json(Path(data_dir) / 'manifest.json')
    keys = [(row['id'], seed_value) for row in manifest['prompts'] if row['split'] == 'validation'
            for seed_value in row['noise_seeds']]
    ids = [json.dumps(key, ensure_ascii=False, separators=(',', ':')) for key in keys]
    z, text, target = data['validation']
    if len(ids) != len(z):
        raise ValueError('validation identities do not match tensors')
    variants = ([('one_pass', 1, False)] if model_config.kind == 'm1' else
                [('prior_mean', 1, True), ('prior_sample', 1, False)] if model_config.kind == 'm2' else
                [(f'ddim_{n}', n, False) for n in (1, 2, 4, 8)])
    results = []
    for label, steps, prior_mean in variants:
        examples, squared_sum, total_elements = [], 0., 0
        for i, sample_id in enumerate(ids):
            initial, embedding = z[i:i+1].to(dev), text[i:i+1].to(dev)
            if dev.type == 'cuda':
                torch.cuda.synchronize(dev)
            started = time.perf_counter()
            prediction, seeds = map_individually(model, initial, embedding, [sample_id], master_seed=seed,
                                                 stream='validation-inference', sample_steps=steps, prior_mean=prior_mean)
            if dev.type == 'cuda':
                torch.cuda.synchronize(dev)
            elapsed = time.perf_counter() - started
            pred, initial, truth = prediction.cpu().double(), z[i:i+1].double(), target[i:i+1].double()
            if not torch.isfinite(pred).all():
                raise FloatingPointError('nonfinite prediction')
            error = (pred - truth).square().sum().item()
            p, t = (pred - initial).flatten(), (truth - initial).flatten()
            denominator = float(torch.linalg.vector_norm(p) * torch.linalg.vector_norm(t))
            cosine = float(torch.dot(p, t) / denominator) if denominator else None
            squared_sum += error
            total_elements += truth.numel()
            examples.append({'prompt_id': keys[i][0], 'noise_seed': keys[i][1], 'mapper_seed': seeds[0],
                             'latent_mse': error / truth.numel(), 'correction_cosine': cosine,
                             'mapper_seconds': elapsed})
        results.append({'variant': label, 'sample_steps': steps, 'prior_mean': prior_mean,
                        'latent_mse': squared_sum / total_elements, 'examples': examples})
    baseline = float((z.double() - target.double()).square().mean())
    result = {'schema': 'mapper-validation-inference-v1', 'split': 'validation', 'label': provenance['kind'],
              'checkpoint_sha256': before, 'data_provenance': provenance, 'trial_index': config['trial_index'],
              'selected_validation_mse': metrics['best_validation_mse'], 'model_kind': model_config.kind,
              'sampling_seed': seed, 'stream': 'validation-inference', 'identity_latent_mse': baseline,
              'results': results, 'hardware': {'device': str(dev), 'python': platform.python_version(),
              'torch': str(torch.__version__), 'cuda_runtime': torch.version.cuda,
              'gpu_name': torch.cuda.get_device_name(dev) if dev.type == 'cuda' else None,
              'gpu_total_bytes': torch.cuda.get_device_properties(dev).total_memory if dev.type == 'cuda' else None,
              'peak_allocated_bytes': torch.cuda.max_memory_allocated(dev) if dev.type == 'cuda' else None,
              'peak_reserved_bytes': torch.cuda.max_memory_reserved(dev) if dev.type == 'cuda' else None},
              'limitations': ['Validation only; not a held-out test result.', 'Timings include Python and synchronization; no warmup or image generation.',
                              'Per-example RNG differs from training validation batch RNG; scores are not checkpoint-selection scores.',
                              'Hashes do not prove provenance, semantic disjointness, or test custody.']}
    with Path(output).open('x', encoding='utf-8') as f:
        json.dump(result, f, indent=2, sort_keys=True, allow_nan=False)
        f.write('\n')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', required=True)
    parser.add_argument('--run', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--mode', choices=('real', 'synthetic-fixture'), required=True)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    parser.add_argument('--seed', type=int, default=1234)
    args = parser.parse_args()
    result = run(args.data, args.run, args.output, mode=args.mode, device=args.device, seed=args.seed)
    print(json.dumps({'output': args.output, 'label': result['label'], 'model_kind': result['model_kind']}))


if __name__ == '__main__':
    main()
