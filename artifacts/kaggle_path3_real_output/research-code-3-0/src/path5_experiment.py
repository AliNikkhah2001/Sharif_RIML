"""Train a single Path5/M2/M3 validation-only exploratory trial.

Input is a mapper-sweep synthetic fixture or real export; test data are forbidden.
The checkpoint and selected policy use no teacher at inference. Never load untrusted checkpoints.
"""
from __future__ import annotations
import argparse
from dataclasses import asdict
import json
import os
import platform
import subprocess
import time
from pathlib import Path

import torch

from .mapper_sweep import load_fixture, load_real_export, digest
from .mapper_training import MapperTrainer, TrainingConfig, _fingerprint
from .production_mappers import MapperConfig
from .mapper_sampling import derive_sample_seed
from .path5_mixture import Path5Config, make_model
from .research_checkpoint import atomic, identity


def _groups(root):
    manifest = json.loads((Path(root) / 'manifest.json').read_text())
    rows = manifest['prompts']
    if any(not isinstance(r.get('group_id'), str) or not r['group_id'].strip() for r in rows):
        raise ValueError('each train and validation prompt requires a nonempty group_id for grouped evaluation')
    return [r['group_id'] for r in rows if r['split'] == 'validation' for _ in r['noise_seeds']]


def bootstrap(values, groups, seed=999, draws=1000):
    """Resample independent prompt groups; seeds within group are not independent."""
    if len(values) != len(groups) or not values:
        raise ValueError('invalid grouped values')
    unique = sorted(set(groups))
    means = [sum(v for v, g in zip(values, groups) if g == key) / groups.count(key) for key in unique]
    generator = torch.Generator().manual_seed(seed)
    samples = torch.tensor(means, dtype=torch.float64)[torch.randint(len(means), (draws, len(means)), generator=generator)].mean(1)
    return {'group_mean': sum(means) / len(means), 'bootstrap_95': torch.quantile(samples, torch.tensor([.025, .975], dtype=torch.float64)).tolist(), 'groups': len(unique), 'draws': draws, 'seed': seed}


@torch.no_grad()
def evaluate(model, kind, data, groups, *, device, seed, count, noise_scale=1., policy='first', sample_steps=4):
    z, text, target = data
    model.eval()
    errors, diversity, baseline, likelihoods = [], [], [], []
    records = []
    for i in range(len(z)):
        x, t, y = (v[i:i+1].to(device) for v in (z, text, target))
        sample_id = str(i)  # manifest file hash and row ordering are recorded in the run metadata.
        if kind == 'path5':
            likelihoods.append(float(model.log_prob(x, t, y).item() / x[0].numel()))
            candidates, scores, seeds, components = model.candidates(x, t, sample_id=sample_id, seed=seed, count=count, noise_scale=noise_scale, score_candidates=policy == 'ranker')
            chosen = 0 if policy == 'first' else int(scores.argmin())
            info = {'seeds': seeds, 'components': components, 'selected': chosen, 'predicted_errors': scores.cpu().tolist()}
        else:
            candidates, seeds = [], []
            for j in range(count):
                s = derive_sample_seed(seed, f'{kind}-candidate-{j}', sample_id)
                seeds.append(s)
                rng = torch.Generator(device=device).manual_seed(s)
                candidates.append(model.map(x, t, generator=rng, prior_mean=False, sample_steps=sample_steps))
            candidates = torch.cat(candidates)
            chosen = 0
            info = {'seeds': seeds, 'selected': 0}
        errors.append(float((candidates[chosen] - y[0]).square().mean()))
        baseline.append(float((x-y).square().mean()))
        # Unbiased mean of pairwise squared differences; zero for one candidate.
        diversity.append(float(torch.pdist(candidates.flatten(1)).square().mean() / candidates[0].numel()) if count > 1 else 0.)
        records.append(info)
    return {'mse': bootstrap(errors, groups), 'identity_mse': bootstrap(baseline, groups),
            'paired_mse_difference_vs_identity': bootstrap([a-b for a, b in zip(errors, baseline)], groups),
            'latent_diversity': bootstrap(diversity, groups), 'per_example_mse': errors,
            'group_ids': groups, 'records': records,
            'normalized_correction_log_likelihood_per_coordinate': bootstrap(likelihoods, groups) if likelihoods else None}


def run(root, config, index, output, *, fixture=False, device='cpu', resume=None, stop_after_steps=None):
    if config.get('schema') != 'path5-sweep-v1':
        raise ValueError('invalid config schema')
    trials = config['trials']
    if not 0 <= index < len(trials):
        raise ValueError('invalid trial index')
    trial = trials[index]
    data, provenance = (load_fixture if fixture else load_real_export)(root)
    groups = _groups(root)
    if len(groups) != len(data['validation'][0]):
        raise ValueError('invalid validation grouping')
    dest = Path(output)
    dest.mkdir(parents=True, exist_ok=False)
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    if torch.device(device).type not in ('cpu', 'cuda'):
        raise ValueError('device must be cpu or cuda')
    if device.startswith('cuda') and os.environ['CUBLAS_WORKSPACE_CONFIG'] not in (':4096:8', ':16:8'):
        raise ValueError('invalid deterministic CUBLAS_WORKSPACE_CONFIG')
    torch.use_deterministic_algorithms(True, warn_only=True)
    if device.startswith('cuda') and not torch.cuda.is_available():
        raise ValueError('CUDA not available')
    train = data['train']
    channels, text_dim = train[0].shape[1], train[1].shape[1]
    kind = trial['kind']
    seed = trial['seed']
    cfg = TrainingConfig(batch_size=trial['batch_size'], learning_rate=trial['learning_rate'], seed=seed)
    if kind == 'path5':
        mc = Path5Config(channels, text_dim, width=trial['width'], components=trial['components'], noise_std=trial['noise_std'], gate_balance=trial['gate_balance'], rank_weight=trial['rank_weight'])
        model = make_model(mc, seed).to(device)
        delta = train[2].double() - train[0].double()
        model.set_normalization(float(delta.mean()), max(float(delta.std(unbiased=False)), 1e-6))
        opt = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate, weight_decay=0.)
        shuffle = torch.Generator().manual_seed(seed + 1)
        rng = torch.Generator(device=device).manual_seed(seed + 2)
        trainer = None
    elif kind in ('m2', 'm3'):
        mc = MapperConfig(kind=kind, channels=channels, text_dim=text_dim, width=trial['width'], latent_dim=trial['latent_dim'], diffusion_steps=trial['diffusion_steps'])
        trainer = MapperTrainer(mc, cfg, train, device=device, provenance=provenance)
        model = trainer.model
    else:
        raise ValueError('kind must be path5, m2 or m3')
    try:
        revision = subprocess.run(['git', 'rev-parse', 'HEAD'], capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        revision = 'unknown'
    sources = [Path(__file__).with_name(name) for name in ('path5_experiment.py', 'path5_mixture.py', 'production_mappers.py', 'mapper_training.py', 'mapper_sampling.py', 'mapper_sweep.py', 'teacher_dataset.py', 't2i_prompt_manifest.py', 'research_checkpoint.py')]
    metadata = {'trial': trial, 'trial_index': index, 'config': config, 'provenance': provenance, 'train_hash': _fingerprint(train), 'validation_hash': _fingerprint(data['validation']), 'revision': revision, 'source_sha256': {p.name: digest(p) for p in sources}, 'python': platform.python_version(), 'platform': platform.platform(), 'torch': str(torch.__version__), 'cuda_runtime': torch.version.cuda, 'device': device, 'device_name': torch.cuda.get_device_name(torch.device(device)) if device.startswith('cuda') else platform.processor(), 'gpu_total_bytes': torch.cuda.get_device_properties(torch.device(device)).total_memory if device.startswith('cuda') else None, 'cublas_workspace_config': os.environ['CUBLAS_WORKSPACE_CONFIG'], 'deterministic_algorithms': True, 'synthetic_not_research': fixture}
    if stop_after_steps is not None and not fixture: raise ValueError('stop_after_steps is restricted to synthetic software checks')
    if stop_after_steps is not None and (type(stop_after_steps) is not int or stop_after_steps < 1): raise ValueError('stop_after_steps must be positive')
    history, epoch, step, cursor, order, metrics = [], 0, 0, 0, None, None
    if resume:
        state = torch.load(resume, map_location='cpu', weights_only=True)
        if state.get('format') != 'path5-resume-v1': raise ValueError('invalid Path 5 resume checkpoint')
        identity(state['metadata'], metadata, ('trial_index', 'trial', 'config', 'provenance', 'train_hash', 'validation_hash', 'source_sha256', 'python', 'platform', 'torch', 'cuda_runtime', 'device', 'device_name', 'gpu_total_bytes', 'cublas_workspace_config'))
        model.load_state_dict(state['model'])
        if trainer is None:
            opt.load_state_dict(state['optimizer']); shuffle.set_state(state['shuffle_rng']); rng.set_state(state['loss_rng'])
        else:
            trainer.optimizer.load_state_dict(state['optimizer']); trainer.shuffle_rng.set_state(state['shuffle_rng']); trainer.loss_rng.set_state(state['loss_rng'])
            trainer.epoch, trainer.step, trainer.cursor, trainer.permutation = state['epoch'], state['step'], state['cursor'], state['order']
        torch.set_rng_state(state['torch_rng'])
        if device.startswith('cuda'): torch.cuda.set_rng_state(state['cuda_rng'], torch.device(device))
        history, epoch, step, cursor, order, metrics = state['history'], state['epoch'], state['step'], state['cursor'], state['order'], state['metrics']
    atomic(dest / 'metadata.json', metadata)
    if device.startswith('cuda'): torch.cuda.reset_peak_memory_stats(torch.device(device))
    start = time.perf_counter()
    def save_state():
        state = {'format': 'path5-resume-v1', 'metadata': metadata, 'model': model.state_dict(),
                 'optimizer': (opt if trainer is None else trainer.optimizer).state_dict(),
                 'shuffle_rng': (shuffle if trainer is None else trainer.shuffle_rng).get_state(),
                 'loss_rng': (rng if trainer is None else trainer.loss_rng).get_state(),
                 'torch_rng': torch.get_rng_state(), 'cuda_rng': torch.cuda.get_rng_state(torch.device(device)) if device.startswith('cuda') else None,
                 'epoch': epoch, 'step': step, 'cursor': cursor, 'order': order, 'metrics': metrics, 'history': history}
        atomic(dest / 'last.pt', state, tensor=True)
        atomic(dest / 'metrics.json', {'status': 'training', 'epochs': history, 'step': step, 'cursor': cursor})
    save_state()
    while epoch < trial['epochs']:
        if trainer is None:
            if order is None: order = torch.randperm(len(train[0]), generator=shuffle); cursor = 0
            indices = order[cursor:cursor + cfg.batch_size]
            model.train()
            z, text, target = (v[indices].to(device) for v in train)
            opt.zero_grad(set_to_none=True)
            loss, metrics = model.loss(z, text, target, rng)
            if not torch.isfinite(loss): raise FloatingPointError('nonfinite loss')
            loss.backward()
            if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()): raise FloatingPointError('nonfinite gradients')
            opt.step(); cursor += len(indices); step += 1
            if cursor == len(train[0]):
                epoch += 1; cursor = 0; order = None
                history.append({'epoch': epoch, 'last_batch': metrics})
        else:
            previous_epoch = trainer.epoch
            metrics = trainer.train_step()
            epoch, step, cursor, order = trainer.epoch, trainer.step, trainer.cursor, trainer.permutation
            if epoch != previous_epoch: history.append({'epoch': epoch, 'last_batch': metrics})
        save_state()
        if stop_after_steps is not None and step >= stop_after_steps:
            atomic(dest / 'metrics.json', {'status': 'interrupted', 'epochs': history, 'step': step, 'cursor': cursor})
            return {'status': 'interrupted', 'step': step}
    atomic(dest / 'metrics.json', {'status': 'validation', 'epochs': history, 'step': step})
    if device.startswith('cuda'):
        torch.cuda.synchronize(torch.device(device))
    training_seconds = time.perf_counter() - start
    model.eval()
    validation = []
    if kind == 'path5':
        grid = trial['calibration']
        if not grid:
            raise ValueError('calibration grid must not be empty')
        if not isinstance(trial['min_diversity'], (int, float)) or not 0 <= trial['min_diversity'] < float('inf'):
            raise ValueError('invalid diversity floor')
        for setting in grid:
            if setting.get('policy') not in ('first', 'ranker') or type(setting.get('count')) is not int or setting['count'] < 1:
                raise ValueError('invalid calibration setting')
            result = evaluate(model, kind, data['validation'], groups, device=device, seed=trial['eval_seed'], count=setting['count'], noise_scale=setting['noise_scale'], policy=setting['policy'])
            validation.append({'setting': setting, 'metrics': result})
        eligible = [x for x in validation if x['metrics']['latent_diversity']['group_mean'] >= trial['min_diversity']]
        if not eligible:
            raise ValueError('no calibration setting satisfies minimum diversity')
        selected = min(eligible, key=lambda x: x['metrics']['mse']['group_mean'])
    else:
        setting = {'count': trial['comparison_count'], 'sample_steps': trial['sample_steps'], 'policy': 'first'}
        selected = {'setting': setting, 'metrics': evaluate(model, kind, data['validation'], groups, device=device, seed=trial['eval_seed'], count=setting['count'], sample_steps=setting['sample_steps'])}
        validation.append(selected)
    checkpoint = {'format': 'path5-experiment-v1', 'kind': kind, 'model_config': asdict(mc), 'model': model.state_dict(), 'selected_policy': selected['setting'], 'eval_seed': trial['eval_seed'], 'metadata': metadata}
    if trainer is None:
        checkpoint.update({'optimizer': opt.state_dict(), 'shuffle_rng': shuffle.get_state(), 'loss_rng': rng.get_state(), 'epochs': trial['epochs']})
    atomic(dest / 'path5_model.pt', checkpoint, tensor=True)
    if trainer is not None:
        trainer.save(dest / 'path5_trainer.pt')
    atomic(dest / 'path5_results.json', {'label': provenance['kind'], 'training_seconds': training_seconds, 'peak_cuda_allocated_bytes': torch.cuda.max_memory_allocated(torch.device(device)) if device.startswith('cuda') else None, 'peak_cuda_reserved_bytes': torch.cuda.max_memory_reserved(torch.device(device)) if device.startswith('cuda') else None, 'history': history, 'validation': validation, 'selected': selected, 'checkpoint_sha256': digest(dest / 'path5_model.pt')})
    atomic(dest / 'metrics.json', {'status': 'complete', 'epochs': history, 'step': step})
    return selected


def load_model(path, device='cpu'):
    """Load trusted checkpoint for target-free inference."""
    from .production_mappers import create_mapper
    p = torch.load(path, map_location='cpu', weights_only=True)
    if p['format'] != 'path5-experiment-v1':
        raise ValueError('unsupported checkpoint')
    if p['kind'] == 'path5':
        model = make_model(Path5Config(**p['model_config']), 0)
    else:
        model = create_mapper(MapperConfig(**p['model_config']))
    model.load_state_dict(p['model'])
    return model.to(device).eval(), p['selected_policy'], p['eval_seed']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', required=True)
    parser.add_argument('--config', required=True)
    parser.add_argument('--trial', required=True, type=int)
    parser.add_argument('--output', required=True)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--fixture', action='store_true')
    parser.add_argument('--resume', help='trusted last.pt; resume into a new output directory')
    parser.add_argument('--stop-after-steps', type=int, help='cooperative interruption after total update count')
    args = parser.parse_args()
    run(args.data, json.loads(Path(args.config).read_text()), args.trial, args.output, fixture=args.fixture, device=args.device, resume=args.resume, stop_after_steps=args.stop_after_steps)


if __name__ == '__main__':
    main()
