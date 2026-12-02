"""Section 8 shared-residual refinement; train/validation only, never test.

Teacher-distance prediction is a proxy, not epistemic uncertainty or VQA.
Only load checkpoints and datasets from trusted sources.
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
from torch import nn
import torch.nn.functional as F

from .production_mappers import ConditionalCNN, MapperConfig
from .mapper_training import _check_data, _fingerprint
from .mapper_sweep import digest, load_fixture, load_real_export, revision
from .research_checkpoint import atomic, identity


class Refinement(nn.Module):
    def __init__(self, channels, text_dim, width, scale, steps=4):
        super().__init__()
        if steps != 4 or scale <= 0 or not math.isfinite(scale):
            raise ValueError('expected four steps and finite positive train-only scale')
        self.channels, self.text_dim, self.width, self.steps = channels, text_dim, width, steps
        self.register_buffer('scale', torch.tensor(scale))
        self.update = ConditionalCNN(channels * 2, channels, width, text_dim + 1)
        self.risk = nn.Sequential(nn.Linear(2 * channels + text_dim + 1, width), nn.SiLU(), nn.Linear(width, 1), nn.Softplus())

    def advance(self, original, state, text, step):
        phase = text.new_full((len(text), 1), step / self.steps)
        correction = self.update(torch.cat((original, state), 1), torch.cat((text, phase), 1)) * self.scale
        return state + correction

    def predict_risk(self, original, state, text, step):
        # Detachment prevents auxiliary risk supervision from changing the mapper.
        phase = text.new_full((len(text), 1), step / self.steps)
        features = torch.cat((original.mean((2, 3)), state.detach().mean((2, 3)), text, phase), 1)
        return self.risk(features).squeeze(1)

    def training_loss(self, z, text, target, risk_weight):
        state = z
        recons, risks = [], []
        for step in range(1, self.steps + 1):
            state = self.advance(z, state, text, step)
            error = ((state - target) / self.scale).square().flatten(1).mean(1)
            recons.append(error.mean())
            risks.append(F.mse_loss(self.predict_risk(z, state, text, step), torch.log1p(error.detach())))
        recon, risk = torch.stack(recons).mean(), torch.stack(risks).mean()
        return recon + risk_weight * risk, recon, risk


@torch.no_grad()
def trajectory(model, z, text):
    state, states, risks = z, [], []
    for step in range(1, model.steps + 1):
        state = model.advance(z, state, text, step)
        states.append(state)
        risks.append(model.predict_risk(z, state, text, step))
    return torch.stack(states, 1), torch.stack(risks, 1)


def choose_threshold(states, risks, target, thresholds, max_mean_steps):
    """Validation-only choice: min proxy MSE under mean-step budget, ties lower threshold."""
    if not thresholds or not 1 <= max_mean_steps <= states.shape[1]:
        raise ValueError('invalid calibration candidates or budget')
    if any(isinstance(t, bool) or not isinstance(t, (int, float)) or not math.isfinite(t) or t < 0 for t in thresholds):
        raise ValueError('thresholds must be finite nonnegative numbers')
    rows = []
    for threshold in sorted(set(thresholds)):
        stop = risks[:, :-1] <= threshold
        steps = torch.full((len(target),), states.shape[1], dtype=torch.long, device=states.device)
        for idx in reversed(range(states.shape[1] - 1)):
            steps = torch.where(stop[:, idx], idx + 1, steps)
        selected = states[torch.arange(len(target), device=states.device), steps - 1]
        mse = float((selected - target).double().square().mean())
        mean_steps = float(steps.double().mean())
        rows.append({'threshold': threshold, 'mean_steps': mean_steps, 'mse': mse})
    feasible = [r for r in rows if r['mean_steps'] <= max_mean_steps]
    if not feasible:
        raise ValueError('no threshold meets validation step budget; add candidates or revise budget before test')
    winner = min(feasible, key=lambda r: (r['mse'], r['threshold']))
    return winner['threshold'], rows


@torch.no_grad()
def infer(model, z, text, policy, *, threshold=None, fixed_steps=None, max_steps=None):
    """Actually skip refinement and risk computations after each example stops."""
    if policy not in ('adaptive', 'fixed', 'random'):
        raise ValueError('unknown policy')
    if policy == 'adaptive' and (threshold is None or not math.isfinite(threshold) or threshold < 0):
        raise ValueError('adaptive policy requires nonnegative finite threshold')
    if policy != 'adaptive' and (type(fixed_steps) is not int or not 1 <= fixed_steps <= model.steps):
        raise ValueError('fixed/random require an integer step count 1..4')
    limit = model.steps if max_steps is None else max_steps
    if type(limit) is not int or not 1 <= limit <= model.steps:
        raise ValueError('invalid maximum step count')
    if policy != 'adaptive' and fixed_steps > limit:
        raise ValueError('fixed step count exceeds maximum')
    state = z
    for step in range(1, limit + 1):
        state = model.advance(z, state, text, step)
        if policy == 'adaptive':
            if step == limit or float(model.predict_risk(z, state, text, step).item()) <= threshold:
                return state, step
        elif step == fixed_steps:
            return state, step
    raise AssertionError('unreachable')


def sync(device):
    if device.type == 'cuda':
        torch.cuda.synchronize(device)


@torch.no_grad()
def measure_policy(model, data, device, policy, *, threshold=None, step_counts=None, cap_deadline=None, max_steps=None):
    z, text, target = data
    rows = []
    for i in range(len(z)):
        if cap_deadline is not None and time.monotonic() >= cap_deadline:
            raise TimeoutError('cooperative wall cap reached')
        zi, pi, yi = z[i:i+1].to(device), text[i:i+1].to(device), target[i:i+1].to(device)
        sync(device)
        start = time.perf_counter()
        out, steps = infer(model, zi, pi, policy, threshold=threshold,
                           fixed_steps=None if step_counts is None else int(step_counts[i]), max_steps=max_steps)
        sync(device)
        elapsed = time.perf_counter() - start
        rows.append({'mse': float((out - yi).double().square().mean()), 'steps': steps,
                     'correction_l2': float((out - zi).double().norm()), 'mapper_seconds': elapsed})
    return rows


def summary(rows):
    times = sorted(r['mapper_seconds'] for r in rows)
    steps = [r['steps'] for r in rows]
    return {'mse': sum(r['mse'] for r in rows) / len(rows), 'mean_steps': sum(steps) / len(steps),
            'step_histogram': {str(k): steps.count(k) for k in range(1, 5)},
            'mean_mapper_seconds': sum(times) / len(times),
            'p95_mapper_seconds': times[math.ceil(.95 * len(times)) - 1], 'examples': rows}


def validate_checkpoint(path, *, data_hash=None, config=None):
    p = torch.load(path, map_location='cpu', weights_only=True)
    if not isinstance(p, dict) or set(p) != {'format', 'model_args', 'model', 'config', 'train_hash', 'epoch', 'validation_mse'} or p['format'] != 'path3-v1':
        raise ValueError('invalid path3 checkpoint schema')
    if data_hash is not None and p['train_hash'] != data_hash:
        raise ValueError('checkpoint training data mismatch')
    if config is not None and p['config'] != config:
        raise ValueError('checkpoint configuration mismatch')
    if type(p['epoch']) is not int or p['epoch'] < 1 or not math.isfinite(p['validation_mse']):
        raise ValueError('invalid checkpoint selection metadata')
    model = Refinement(**p['model_args'])
    model.load_state_dict(p['model'], strict=True)
    if any(not torch.isfinite(t).all() for t in model.state_dict().values()) or model.scale.item() <= 0:
        raise ValueError('nonfinite or invalid checkpoint weights')
    return model.eval(), p


def category_summary(policies, categories):
    if categories is None:
        return None
    if not isinstance(categories, list) or not categories or any(not isinstance(c, str) or not c for c in categories):
        raise ValueError('invalid validation categories')
    result = {}
    for policy, info in policies.items():
        if len(info['examples']) != len(categories):
            raise ValueError('validation category count mismatch')
        result[policy] = {category: summary([row for row, c in zip(info['examples'], categories) if c == category])
                          for category in sorted(set(categories))}
    return result


def run(data, provenance, config, output, device='cpu', categories=None, *, resume=None, stop_after_steps=None):
    required = {'channels', 'text_dim', 'width', 'batch_size', 'learning_rate', 'risk_weight', 'epochs', 'seed', 'random_seed', 'thresholds', 'max_mean_steps', 'wall_seconds_cap'}
    if set(config) != required:
        raise ValueError('invalid path3 configuration fields')
    for key in ('channels', 'text_dim', 'width', 'batch_size', 'epochs'):
        if type(config[key]) is not int or config[key] < 1:
            raise ValueError(f'{key} must be a positive integer')
    for key in ('seed', 'random_seed'):
        if type(config[key]) is not int or not 0 <= config[key] < 2**63 - 1:
            raise ValueError(f'invalid {key}')
    for key in ('learning_rate', 'risk_weight', 'wall_seconds_cap', 'max_mean_steps'):
        val = config[key]
        if isinstance(val, bool) or not isinstance(val, (float, int)) or not math.isfinite(val) or val < 0:
            raise ValueError(f'invalid {key}')
    if config['learning_rate'] == 0 or config['wall_seconds_cap'] == 0:
        raise ValueError('learning rate and wall cap must be positive')
    if not 1 <= config['max_mean_steps'] <= 4:
        raise ValueError('max_mean_steps must be between 1 and 4')
    if not isinstance(config['thresholds'], list) or not config['thresholds'] or any(
        isinstance(t, bool) or not isinstance(t, (int, float)) or not math.isfinite(t) or t < 0
        for t in config['thresholds']
    ):
        raise ValueError('thresholds must be a nonempty list of finite nonnegative numbers')
    if set(data) != {'train', 'validation'}:
        raise ValueError('only train and validation splits are permitted')
    check_config = MapperConfig(kind='m1', channels=config['channels'], text_dim=config['text_dim'], width=config['width'])
    for split in data.values():
        _check_data(split, check_config)
    if data['train'][0].shape[1:] != data['validation'][0].shape[1:]:
        raise ValueError('split latent shapes differ')
    dev = torch.device(device)
    if dev.type not in ('cpu', 'cuda') or (dev.type == 'cuda' and not torch.cuda.is_available()):
        raise ValueError('requested device unavailable')
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    if dev.type == 'cuda' and os.environ['CUBLAS_WORKSPACE_CONFIG'] not in (':4096:8', ':16:8'):
        raise ValueError('invalid deterministic CUBLAS_WORKSPACE_CONFIG')
    torch.use_deterministic_algorithms(True, warn_only=True)
    if dev.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(dev)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    deadline = started + config['wall_seconds_cap']
    train = data['train']
    train_hash = _fingerprint(train)
    val_hash = _fingerprint(data['validation'])
    scale = max(float((train[2].double() - train[0].double()).std(unbiased=False)), 1e-6)
    args = {'channels': config['channels'], 'text_dim': config['text_dim'], 'width': config['width'], 'scale': scale, 'steps': 4}
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(config['seed'])
        model = Refinement(**args).to(dev)
    optim = torch.optim.AdamW(model.parameters(), lr=config['learning_rate'], weight_decay=0.0)
    rng = torch.Generator().manual_seed(config['seed'] + 1)
    history, best = [], math.inf
    metadata = {'config': config, 'provenance': provenance, 'train_hash': train_hash, 'validation_hash': val_hash,
                'train_scale': scale, 'revision': revision(), 'source_sha256': {p: digest(Path(__file__).with_name(p)) for p in ('path3_refinement.py', 'production_mappers.py', 'mapper_sweep.py', 'mapper_training.py', 'teacher_dataset.py', 't2i_prompt_manifest.py')},
                'hardware': {'device': str(dev), 'gpu': torch.cuda.get_device_name(dev) if dev.type == 'cuda' else None,
                             'gpu_total_bytes': torch.cuda.get_device_properties(dev).total_memory if dev.type == 'cuda' else None,
                             'platform': platform.platform(), 'python': platform.python_version(), 'torch': str(torch.__version__), 'cuda': torch.version.cuda},
                'deterministic_algorithms': True, 'cublas_workspace_config': os.environ['CUBLAS_WORKSPACE_CONFIG'],
                'selection': 'minimum validation four-step original-unit MSE; earliest epoch on ties',
                'limitations': 'teacher MSE is not VQA; validation tuning is optimistic; cooperative cap is not a hard stop'}
    metadata['categories'] = categories
    metadata['source_sha256']['research_checkpoint.py'] = digest(Path(__file__).with_name('research_checkpoint.py'))
    if stop_after_steps is not None and provenance.get('kind') not in ('synthetic_smoke_not_research', 'synthetic_fixture_not_research'):
        raise ValueError('stop_after_steps is restricted to synthetic software checks')
    if stop_after_steps is not None and (type(stop_after_steps) is not int or stop_after_steps < 1):
        raise ValueError('stop_after_steps must be positive')
    epoch, cursor, step, permutation, losses, best_payload = 0, 0, 0, None, [], None
    if resume:
        state = torch.load(resume, map_location='cpu', weights_only=True)
        if state.get('format') != 'path3-resume-v1': raise ValueError('invalid Path 3 resume checkpoint')
        identity(state['metadata'], metadata, ('config', 'provenance', 'train_hash', 'validation_hash', 'categories', 'source_sha256', 'hardware', 'cublas_workspace_config'))
        model.load_state_dict(state['model']); optim.load_state_dict(state['optimizer'])
        rng.set_state(state['shuffle_rng']); torch.set_rng_state(state['torch_rng'])
        if dev.type == 'cuda': torch.cuda.set_rng_state(state['cuda_rng'], dev)
        epoch, cursor, step = state['epoch'], state['cursor'], state['step']
        permutation, losses, history, best, best_payload = state['permutation'], state['losses'], state['history'], state['best'], state['best_payload']
        if best_payload is not None: atomic(output / 'best.pt', best_payload, tensor=True)
    atomic(output / 'run.json', metadata)
    def save_state():
        atomic(output / 'last.pt', {'format': 'path3-resume-v1', 'metadata': metadata, 'model': model.state_dict(),
               'optimizer': optim.state_dict(), 'shuffle_rng': rng.get_state(), 'torch_rng': torch.get_rng_state(),
               'cuda_rng': torch.cuda.get_rng_state(dev) if dev.type == 'cuda' else None,
               'epoch': epoch, 'cursor': cursor, 'step': step, 'permutation': permutation, 'losses': losses,
               'history': history, 'best': best, 'best_payload': best_payload}, tensor=True)
        atomic(output / 'metrics.json', {'status': 'training', 'epochs': history, 'step': step, 'cursor': cursor})
    save_state()
    try:
        while epoch < config['epochs']:
            model.train()
            if permutation is None:
                permutation = torch.randperm(len(train[0]), generator=rng); cursor = 0; losses = []
            while cursor < len(train[0]):
                if time.monotonic() >= deadline: raise TimeoutError('cooperative wall cap reached')
                ids = permutation[cursor:cursor + config['batch_size']]
                z, p, y = (x[ids].to(dev) for x in train)
                optim.zero_grad(set_to_none=True)
                loss, recon, risk = model.training_loss(z, p, y, config['risk_weight'])
                if not torch.isfinite(loss): raise FloatingPointError('nonfinite loss')
                loss.backward()
                if any(v.grad is not None and not torch.isfinite(v.grad).all() for v in model.parameters()): raise FloatingPointError('nonfinite gradient')
                optim.step(); losses.append(float(loss.detach())); cursor += len(ids); step += 1
                save_state()
                if stop_after_steps is not None and step >= stop_after_steps:
                    atomic(output / 'metrics.json', {'status': 'interrupted', 'epochs': history, 'step': step, 'cursor': cursor})
                    return {'status': 'interrupted', 'step': step}
            model.eval()
            total, count = 0., 0
            with torch.no_grad():
                for start in range(0, len(data['validation'][0]), config['batch_size']):
                    if time.monotonic() >= deadline: raise TimeoutError('cooperative wall cap reached')
                    z, p, y = (x[start:start+config['batch_size']].to(dev) for x in data['validation'])
                    state = z
                    for _ in range(1, 5): state = model.advance(z, state, p, _)
                    total += float((state - y).double().square().sum()); count += y.numel()
            score = total / count
            if not math.isfinite(score): raise FloatingPointError('nonfinite validation loss')
            history.append({'epoch': epoch + 1, 'train_loss_batch_mean': sum(losses)/len(losses), 'validation_four_step_mse': score})
            if score < best:
                best = score
                best_payload = {'format': 'path3-v1', 'model_args': args, 'model': {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}, 'config': config,
                                'train_hash': train_hash, 'epoch': epoch + 1, 'validation_mse': score}
                atomic(output / 'best.pt', best_payload, tensor=True)
            epoch += 1; permutation = None; cursor = 0; losses = []
            save_state()
        model, checkpoint = validate_checkpoint(output / 'best.pt', data_hash=train_hash, config=config)
        model.to(dev)
        z, p, y = (x.to(dev) for x in data['validation'])
        states, risks = trajectory(model, z, p)
        threshold, candidates = choose_threshold(states, risks, y, config['thresholds'], config['max_mean_steps'])
        mse_steps = (states - y[:, None]).double().square().flatten(2).mean(2)
        calibration = {'risk_prediction_log1p_normalized_mse_mae': float((risks - torch.log1p(mse_steps / model.scale.double().square())).abs().mean()),
                       'per_step_mse': mse_steps.mean(0).cpu().tolist(),
                       'per_step_mean_correction_l2': (states - z[:, None]).double().flatten(2).norm(dim=2).mean(0).cpu().tolist()}
        adaptive = measure_policy(model, data['validation'], dev, 'adaptive', threshold=threshold, cap_deadline=deadline)
        adaptive_counts = torch.tensor([r['steps'] for r in adaptive])
        # Uniform random permutation exactly matches the observed validation histogram.
        perm = torch.randperm(len(adaptive_counts), generator=torch.Generator().manual_seed(config['random_seed']))
        policies = {'adaptive': summary(adaptive), 'random_matched_histogram': summary(measure_policy(model, data['validation'], dev, 'random', step_counts=adaptive_counts[perm], cap_deadline=deadline))}
        threshold_2, candidates_2 = choose_threshold(states[:, :2], risks[:, :2], y, config['thresholds'], min(2, config['max_mean_steps']))
        adaptive_2 = measure_policy(model, data['validation'], dev, 'adaptive', threshold=threshold_2, cap_deadline=deadline, max_steps=2)
        counts_2 = torch.tensor([r['steps'] for r in adaptive_2])
        perm_2 = torch.randperm(len(counts_2), generator=torch.Generator().manual_seed(config['random_seed']))
        policies['adaptive_2'] = summary(adaptive_2)
        policies['random_matched_histogram_2'] = summary(measure_policy(model, data['validation'], dev, 'random', step_counts=counts_2[perm_2], cap_deadline=deadline))
        for n in (1, 2, 4):
            policies[f'fixed_{n}'] = summary(measure_policy(model, data['validation'], dev, 'fixed', step_counts=[n] * len(z), cap_deadline=deadline))
        result = {'status': 'complete', 'epochs': history, 'best_epoch': checkpoint['epoch'], 'best_validation_mse': best,
                  'best_checkpoint_sha256': digest(output / 'best.pt'), 'threshold': threshold, 'threshold_candidates': candidates,
                  'threshold_2': threshold_2, 'threshold_candidates_2': candidates_2,
                  'risk_diagnostics': calibration, 'validation_policies': policies,
                  'validation_categories': category_summary(policies, categories),
                  'identity_validation_mse': float((z-y).double().square().mean()),
                  'elapsed_seconds': time.monotonic()-started,
                  'peak_torch_allocated_bytes': torch.cuda.max_memory_allocated(dev) if dev.type == 'cuda' else None,
                  'peak_torch_reserved_bytes': torch.cuda.max_memory_reserved(dev) if dev.type == 'cuda' else None,
                  'label': provenance.get('kind', 'unverified')}
        atomic(output / 'metrics.json', result)
        return result
    except Exception as exc:
        atomic(output / 'metrics.json', {'status': 'time_cap_reached' if isinstance(exc, TimeoutError) else 'failed',
                                              'error': str(exc), 'epochs': history, 'elapsed_seconds': time.monotonic()-started})
        raise


def synthetic(seed=9):
    gen = torch.Generator().manual_seed(seed)
    data = {}
    for name, n in (('train', 8), ('validation', 4)):
        z = torch.randn(n, 2, 4, 4, generator=gen)
        p = torch.randn(n, 3, generator=gen)
        data[name] = (z, p, z + 0.1 * torch.tanh(z) + 0.01 * p[:, :1, None, None])
    return data, {'kind': 'synthetic_smoke_not_research', 'fixture_seed': seed}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', required=True, choices=('smoke', 'synthetic-fixture', 'real'))
    parser.add_argument('--data', help='train/validation export directory; not used by smoke')
    parser.add_argument('--config', required=True)
    parser.add_argument('--trial', type=int, required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    parser.add_argument('--resume', help='trusted last.pt; resume into a new output directory')
    parser.add_argument('--stop-after-steps', type=int, help='cooperative interruption after total update count')
    opts = parser.parse_args()
    matrix = json.loads(Path(opts.config).read_text())
    if matrix.get('schema') != 'path3-sweep-v1' or not 0 <= opts.trial < len(matrix['trials']):
        raise ValueError('invalid sweep or trial index')
    if opts.mode != 'smoke' and not opts.data:
        parser.error('--data is required for export modes')
    data, provenance = synthetic() if opts.mode == 'smoke' else (load_fixture(opts.data) if opts.mode == 'synthetic-fixture' else load_real_export(opts.data))
    categories = None
    if opts.mode != 'smoke':
        manifest = json.loads((Path(opts.data) / 'manifest.json').read_text())
        rows = [r for r in manifest['prompts'] if r['split'] == 'validation']
        if all(isinstance(r.get('category'), str) and r['category'] for r in rows):
            categories = [r['category'] for r in rows for _ in r['noise_seeds']]
    result = run(data, provenance, matrix['trials'][opts.trial], opts.output, opts.device, categories=categories, resume=opts.resume, stop_after_steps=opts.stop_after_steps)
    print(json.dumps({'status': result['status'], 'label': result.get('label', provenance['kind']), 'output': opts.output}))


if __name__ == '__main__':
    main()
