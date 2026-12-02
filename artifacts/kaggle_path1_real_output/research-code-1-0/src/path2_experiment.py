"""Validation-only frequency-aware residual experiment; never reads test data.

Inputs use the existing mapper export/fixture schemas. Checkpoints are trusted
local artifacts only. Frequency bands are latent-grid diagnostics, not claims
about perceptual or image frequency. No generator or image evaluator is run.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import time
from pathlib import Path

import torch
from torch import nn
import torch.nn.functional as F

from .mapper_sweep import load_fixture, load_real_export, revision, digest
from .production_mappers import ConditionalCNN
from .mapper_training import _fingerprint


def bands(x, cutoff):
    """Disjoint radial bands in cycles/pixel; their sum reconstructs x."""
    h, w = x.shape[-2:]
    fy = torch.fft.fftfreq(h, device=x.device)[:, None]
    fx = torch.fft.fftfreq(w, device=x.device)[None, :]
    mask = (fy.square() + fx.square()) <= cutoff ** 2
    spectrum = torch.fft.fft2(x, norm='ortho')
    low = torch.fft.ifft2(spectrum * mask, norm='ortho').real
    return low, x - low


class Path2Mapper(nn.Module):
    def __init__(self, channels, text_dim, width, kind, cutoff, pool):
        super().__init__()
        if kind not in ('single', 'coarse', 'multiscale'):
            raise ValueError('invalid architecture')
        if not 0 < cutoff < .5 or type(pool) is not int or pool < 2:
            raise ValueError('invalid frequency cutoff or pooling')
        self.kind, self.cutoff, self.pool = kind, cutoff, pool
        if kind in ('single', 'multiscale'):
            self.local = ConditionalCNN(channels, channels, width, text_dim)
        if kind in ('coarse', 'multiscale'):
            self.coarse = ConditionalCNN(channels, channels, width, text_dim)
        self.register_buffer('mean', torch.zeros(()))
        self.register_buffer('std', torch.ones(()))

    def forward(self, z, text):
        if self.kind == 'single':
            delta = self.local(z, text)
        else:
            size = (max(1, z.shape[-2] // self.pool), max(1, z.shape[-1] // self.pool))
            coarse = self.coarse(F.adaptive_avg_pool2d(z, size), text)
            coarse = F.interpolate(coarse, size=z.shape[-2:], mode='bilinear', align_corners=False)
            delta = bands(coarse, self.cutoff)[0]
            if self.kind == 'multiscale':
                delta = delta + bands(self.local(z, text), self.cutoff)[1]
        return z + delta * self.std + self.mean


def band_mse(error, cutoff):
    # Both are normalized by the full spatial element count, so they sum to MSE.
    low, high = bands(error, cutoff)
    return low.square().mean(), high.square().mean()


def validate_spec(spec):
    expected = {'kind', 'channels', 'text_dim', 'width', 'cutoff', 'pool', 'high_weight',
                'batch_size', 'learning_rate', 'weight_decay', 'seed', 'epochs', 'wall_seconds_cap'}
    if set(spec) != expected:
        raise ValueError('invalid trial fields')
    if spec['kind'] not in ('single', 'coarse', 'multiscale'):
        raise ValueError('invalid kind')
    for k in ('channels', 'text_dim', 'width', 'batch_size', 'epochs'):
        if type(spec[k]) is not int or spec[k] < 1:
            raise ValueError('invalid ' + k)
    if type(spec['pool']) is not int or spec['pool'] < 2:
        raise ValueError('invalid pool')
    if type(spec['seed']) is not int or not 0 <= spec['seed'] < 2**63 - 1:
        raise ValueError('invalid seed')
    for k in ('cutoff', 'high_weight', 'learning_rate', 'weight_decay', 'wall_seconds_cap'):
        if isinstance(spec[k], bool) or not isinstance(spec[k], (float, int)) or not math.isfinite(spec[k]):
            raise ValueError('invalid ' + k)
    if not 0 < spec['cutoff'] < .5 or spec['high_weight'] <= 0 or spec['learning_rate'] <= 0 or spec['weight_decay'] < 0 or spec['wall_seconds_cap'] <= 0:
        raise ValueError('invalid numeric parameters')


def check_data(data, spec):
    if set(data) != {'train', 'validation'}:
        raise ValueError('only train and validation accepted')
    shape = None
    for values in data.values():
        if len(values) != 3:
            raise ValueError('expected z, text, target')
        z, text, target = values
        if any(x.device.type != 'cpu' or x.dtype != torch.float32 or not torch.isfinite(x).all() for x in values):
            raise ValueError('data must be finite CPU float32')
        if z.ndim != 4 or min(z.shape) < 1 or z.shape[1] != spec['channels'] or target.shape != z.shape or text.shape != (len(z), spec['text_dim']):
            raise ValueError('invalid tensor shape')
        if shape is not None and shape != z.shape[1:]:
            raise ValueError('split shape mismatch')
        shape = z.shape[1:]


def atomic_save(path, payload):
    temp = path.with_suffix('.tmp')
    torch.save(payload, temp)
    os.replace(temp, path)


def write_json(path, value):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n')
    os.replace(temp, path)


@torch.no_grad()
def evaluate(model, values, batch_size, device, cutoff, *, identity=False):
    model.eval()
    total = torch.zeros(3, dtype=torch.float64)
    elements = 0
    start = time.monotonic()
    for i in range(0, len(values[0]), batch_size):
        z, text, target = (x[i:i + batch_size].to(device) for x in values)
        prediction = z if identity else model(z, text)
        error = prediction - target
        low, high = band_mse(error, cutoff)
        n = error.numel()
        total += torch.tensor([float(error.square().mean()), float(low), float(high)], dtype=torch.float64) * n
        elements += n
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
    return {'mse': float(total[0] / elements), 'low_mse': float(total[1] / elements),
            'high_mse': float(total[2] / elements), 'seconds': time.monotonic() - start}


def run_trial(spec, data, provenance, output, *, device='cpu', resume=None):
    validate_spec(spec)
    check_data(data, spec)
    if provenance.get('kind') not in ('synthetic_fixture_not_research', 'real_teacher_export_supplier_declared'):
        raise ValueError('unrecognized provenance')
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
    root.mkdir(parents=True, exist_ok=False)
    hashes = {k: _fingerprint(v) for k, v in data.items()}
    source_hashes = {name: digest(Path(__file__).with_name(name)) for name in
                     ('path2_experiment.py', 'mapper_sweep.py', 'mapper_training.py', 'production_mappers.py', 'teacher_dataset.py', 't2i_prompt_manifest.py')}
    metadata = {'spec': spec, 'data_hashes': hashes, 'provenance': provenance, 'revision': revision(),
                'source_sha256': source_hashes, 'python': platform.python_version(), 'torch': str(torch.__version__),
                'cuda_runtime': torch.version.cuda, 'device': str(dev), 'gpu': torch.cuda.get_device_name(dev) if dev.type == 'cuda' else None,
                'gpu_total_bytes': torch.cuda.get_device_properties(dev).total_memory if dev.type == 'cuda' else None,
                'cublas_workspace_config': os.environ['CUBLAS_WORKSPACE_CONFIG'], 'deterministic_algorithms': True,
                'selection': 'minimum validation full MSE, first epoch wins ties',
                'limitation': 'Hash and structural checks do not establish semantic disjointness, authenticity, or test custody.'}
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(spec['seed'])
        model = Path2Mapper(spec['channels'], spec['text_dim'], spec['width'], spec['kind'], spec['cutoff'], spec['pool']).to(dev)
    delta = data['train'][2].double() - data['train'][0].double()
    model.mean.fill_(float(delta.mean()))
    model.std.fill_(max(float(delta.std(unbiased=False)), 1e-6))
    del delta
    optimizer = torch.optim.AdamW(model.parameters(), lr=spec['learning_rate'], weight_decay=spec['weight_decay'])
    shuffle = torch.Generator(device='cpu').manual_seed(spec['seed'] + 1)
    epoch = step = cursor = 0
    permutation = None
    history, best = [], math.inf
    if resume:
        state = torch.load(resume, map_location='cpu', weights_only=True)
        # Exact same protocol, data, source and device type; preserve shuffle state.
        for k in ('spec', 'data_hashes', 'source_sha256', 'provenance', 'torch', 'cuda_runtime'):
            if state['metadata'][k] != metadata[k]:
                raise ValueError('checkpoint mismatch: ' + k)
        if torch.device(state['metadata']['device']).type != dev.type:
            raise ValueError('checkpoint device type mismatch')
        model.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        shuffle.set_state(state['shuffle_rng'])
        epoch, step, cursor, permutation = state['epoch'], state['step'], state['cursor'], state['permutation']
        history, best = state['history'], state['best']
        # Carry best model forward when restarting in a fresh output directory.
        if state['best_model'] is not None:
            atomic_save(root / 'best.pt', state['best_model'])
    best_model = state['best_model'] if resume else None
    metadata['parameter_count'] = sum(p.numel() for p in model.parameters())
    write_json(root / 'config.json', metadata)
    baseline = evaluate(model, data['validation'], spec['batch_size'], dev, spec['cutoff'], identity=True)
    train_spectrum = evaluate(model, data['train'], spec['batch_size'], dev, spec['cutoff'], identity=True)
    started = time.monotonic()
    status = 'complete'

    def checkpoint():
        return {'format': 'path2-checkpoint-v1', 'metadata': metadata, 'model': model.state_dict(),
                'optimizer': optimizer.state_dict(), 'epoch': epoch, 'step': step, 'cursor': cursor,
                'permutation': permutation, 'shuffle_rng': shuffle.get_state(), 'history': history,
                'best': best, 'best_model': best_model}

    try:
        while epoch < spec['epochs']:
            if time.monotonic() - started >= spec['wall_seconds_cap']:
                status = 'time_cap_reached'
                break
            model.train()
            if permutation is None:
                permutation = torch.randperm(len(data['train'][0]), generator=shuffle)
            ids = permutation[cursor:cursor + spec['batch_size']]
            z, text, target = (x[ids].to(dev) for x in data['train'])
            optimizer.zero_grad(set_to_none=True)
            error = (model(z, text) - target) / model.std
            low, high = band_mse(error, spec['cutoff'])
            loss = low + spec['high_weight'] * high
            if not torch.isfinite(loss):
                raise FloatingPointError('nonfinite loss')
            loss.backward()
            if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()):
                raise FloatingPointError('nonfinite gradient')
            optimizer.step()
            cursor += len(ids)
            step += 1
            if cursor == len(data['train'][0]):
                epoch += 1
                cursor, permutation = 0, None
                val = evaluate(model, data['validation'], spec['batch_size'], dev, spec['cutoff'])
                if not math.isfinite(val['mse']):
                    raise FloatingPointError('nonfinite validation metric')
                history.append({'epoch': epoch, 'step': step, 'validation': val, 'last_batch_loss': float(loss.detach())})
                if val['mse'] < best:
                    best = val['mse']
                    # Clone tensors: state_dict references mutable model storage.
                    best_model = {'format': 'path2-model-v1', 'spec': spec,
                                  'model': {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                                  'epoch': epoch, 'validation_mse': best, 'data_hashes': hashes}
                    atomic_save(root / 'best.pt', best_model)
                atomic_save(root / 'last.pt', checkpoint())
                write_json(root / 'metrics.json', {'status': 'running', 'epochs': history})
    except Exception:
        status = 'failed'
        raise
    finally:
        atomic_save(root / 'last.pt', checkpoint())
        write_json(root / 'metrics.json', {'status': status, 'epochs': history,
                   'best_validation_mse': best if math.isfinite(best) else None,
                   'best_checkpoint_sha256': digest(root / 'best.pt') if (root / 'best.pt').exists() else None,
                   'identity_validation': baseline, 'train_correction_spectrum': train_spectrum,
                   'elapsed_seconds_training': time.monotonic() - started,
                   'peak_allocated_bytes': torch.cuda.max_memory_allocated(dev) if dev.type == 'cuda' else None,
                   'peak_reserved_bytes': torch.cuda.max_memory_reserved(dev) if dev.type == 'cuda' else None,
                   'label': provenance['kind']})
    return json.loads((root / 'metrics.json').read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=('synthetic-fixture', 'real'), required=True)
    parser.add_argument('--data', required=True)
    parser.add_argument('--config', required=True)
    parser.add_argument('--trial', type=int, required=True)
    parser.add_argument('--output', required=True, help='new output directory')
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    parser.add_argument('--resume', help='trusted last.pt checkpoint, to a new output directory')
    args = parser.parse_args()
    matrix = json.loads(Path(args.config).read_text())
    if matrix.get('schema') != 'path2-sweep-v1' or not isinstance(matrix.get('trials'), list) or not 0 <= args.trial < len(matrix['trials']):
        raise ValueError('invalid matrix or trial')
    data, provenance = (load_real_export(args.data) if args.mode == 'real' else load_fixture(args.data))
    print(json.dumps(run_trial(matrix['trials'][args.trial], data, provenance, args.output, device=args.device, resume=args.resume), sort_keys=True))


if __name__ == '__main__':
    main()
