"""Independent M1 geometry sweep; local data only, no test data access.

Run: python -m src.m1_geometry_sweep run --mode real --data EXPORT_DIR
  --config configs/m1_geometry_sweep.json --trial 0 --output RUN0 --device cpu
Repeat indices 1 and 2 in separate output directories, then:
  python -m src.m1_geometry_sweep select RUN0 RUN1 RUN2
Resume an interrupted run with the same arguments and --resume. Checkpoints are
trusted local files only. A cooperative deadline cannot interrupt blocked calls;
use an external watchdog for strict limits. Selection requires three completed,
compatible trials, minimum validation original-unit MSE, first epoch then first
trial on exact ties; selection output is JSON on stdout. Keep test externally
sealed and freeze the selected checkpoint before separate final evaluation.

The real export adapter validates hashes and visible group/text checks, not
teacher authenticity, semantic review or test custody. Independently verify them
and authorization before real training. Real exports are supplier-declared. The
synthetic-fixture mode is exclusively a software test. No teacher is generated.
Assuming 1260 float32 pairs of two 4x64x64 latents and 768 text values, raw
storage is ~161 MiB; trainer clones, float64 normalization, workspaces,
checkpoints and OS add overhead. Runtime, host RAM, storage and VRAM ranges are
unknown until profiling representative batches and full validation; no hardware
recommendation is implied. Check available quota and an external stop first.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import tempfile
import time

import torch

from . import mapper_sweep as adapters
from .m1_geometry_loss import m1_geometry_loss
from .mapper_training import MapperTrainer, TrainingConfig, _check_data, _fingerprint
from .production_mappers import MapperConfig


class GeometryTrainer(MapperTrainer):
    """M1 trainer with baseline checkpoint format and explicit geometry metadata."""
    def __init__(self, model_config, train_config, data, *, weight=0.0, **kwargs):
        if model_config.kind != 'm1':
            raise ValueError('geometry loss supports M1 only')
        if isinstance(weight, bool) or not isinstance(weight, (int, float)) or not math.isfinite(weight) or weight < 0:
            raise ValueError('invalid geometry weight')
        super().__init__(model_config, train_config, data, **kwargs)
        self.weight = float(weight)
        self.metadata['geometry_weight'] = self.weight
        self.metadata['geometry_format'] = 1

    def train_step(self):
        # Override only this call; the base trainer retains optimizer, shuffle,
        # finite-gradient and cursor handling. No inference no_grad path is used.
        model = self.model
        def loss(z, text, target, *, generator, step=0):
            model._check(z, text, target)
            prediction = model.net(z, text)
            value, metrics = m1_geometry_loss(prediction, z, target, model.delta_mean, model.delta_std, weight=self.weight)
            if self.weight == 0:
                # Diagnostic only, detached: does not alter baseline autograd.
                with torch.no_grad():
                    _, extra = m1_geometry_loss(prediction.detach(), z, target, model.delta_mean, model.delta_std, weight=1.)
                metrics.update({k: v for k, v in extra.items() if k != 'reconstruction'})
            return value, metrics
        model.loss = loss
        try:
            return super().train_step()
        finally:
            del model.loss

    @classmethod
    def load(cls, path, data, *, device='cpu'):
        obj = super().load(path, data, device=device)
        if obj.metadata.get('geometry_format') != 1:
            raise ValueError('checkpoint lacks geometry metadata')
        weight = obj.metadata.get('geometry_weight')
        if isinstance(weight, bool) or not isinstance(weight, (int, float)) or not math.isfinite(weight) or weight < 0:
            raise ValueError('invalid checkpoint geometry weight')
        obj.weight = float(weight)
        return obj


def spec(matrix, index):
    if not isinstance(matrix, dict) or matrix.get('schema') != 'm1-geometry-sweep-v1' or not isinstance(matrix.get('trials'), list):
        raise ValueError('invalid geometry sweep')
    if type(index) is not int or not 0 <= index < len(matrix['trials']):
        raise ValueError('invalid trial index')
    trial = matrix['trials'][index]
    if not isinstance(trial, dict) or set(trial) != {'model', 'training', 'weight', 'epochs', 'eval_seed', 'wall_seconds_cap'}:
        raise ValueError('invalid trial fields')
    model, training = MapperConfig(**trial['model']), TrainingConfig(**trial['training'])
    if model.kind != 'm1':
        raise ValueError('geometry loss supports M1 only')
    weight, cap = trial['weight'], trial['wall_seconds_cap']
    if isinstance(weight, bool) or not isinstance(weight, (float, int)) or not math.isfinite(weight) or weight < 0:
        raise ValueError('invalid weight')
    if isinstance(cap, bool) or not isinstance(cap, (float, int)) or not math.isfinite(cap) or cap <= 0:
        raise ValueError('invalid wall cap')
    if type(trial['epochs']) is not int or trial['epochs'] < 1 or type(trial['eval_seed']) is not int or not 0 <= trial['eval_seed'] < 2**63:
        raise ValueError('invalid epochs or evaluation seed')
    return trial, model, training


def json_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def atomic_checkpoint(trainer, path):
    fd, tmp = tempfile.mkstemp(prefix='checkpoint-', suffix='.pt', dir=path.parent)
    os.close(fd)
    try:
        trainer.save(tmp)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def atomic_json(path, data):
    fd, tmp = tempfile.mkstemp(prefix='.metrics-', dir=path.parent)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as f:
            json.dump(data, f, sort_keys=True, indent=2, allow_nan=False)
            f.write('\n')
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def run_trial(matrix, index, data, provenance, output, *, device='cpu', resume=False):
    trial, model, training = spec(matrix, index)
    if provenance.get('kind') not in ('synthetic_fixture_not_research', 'real_teacher_export_supplier_declared'):
        raise ValueError('unknown provenance')
    if set(data) != {'train', 'validation'}:
        raise ValueError('only train and validation data allowed')
    for split in ('train', 'validation'):
        _check_data(data[split], model)
    if data['train'][0].shape[1:] != data['validation'][0].shape[1:]:
        raise ValueError('split latent shapes differ')
    dev = torch.device(device)
    if dev.type not in ('cpu', 'cuda') or (dev.type == 'cuda' and not torch.cuda.is_available()):
        raise ValueError('device must be available CPU or CUDA')
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    if dev.type == 'cuda' and os.environ['CUBLAS_WORKSPACE_CONFIG'] not in (':4096:8', ':16:8'):
        raise ValueError('invalid deterministic CUDA workspace')
    torch.use_deterministic_algorithms(True, warn_only=True)
    if dev.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(dev)
    root = Path(output)
    source = Path(__file__).parent
    names = ('m1_geometry_sweep.py', 'm1_geometry_loss.py', 'mapper_sweep.py', 'mapper_training.py', 'production_mappers.py', 'teacher_dataset.py', 't2i_prompt_manifest.py')
    source_hashes = {name: adapters.digest(source / name) for name in names}
    binding = {'matrix_sha256': json_hash(matrix), 'trial_index': index, 'trial': trial,
               'train_tensor_sha256': _fingerprint(data['train']), 'validation_tensor_sha256': _fingerprint(data['validation']),
               'provenance': provenance, 'source_sha256': source_hashes, 'device_type': dev.type,
               'torch_version': str(torch.__version__)}
    if resume:
        if not root.is_dir():
            raise ValueError('resume output directory missing')
        trainer = GeometryTrainer.load(root / 'last.pt', data['train'], device=dev)
        state = trainer.metadata.get('geometry_run')
        if not isinstance(state, dict) or state.get('binding') != binding or trainer.weight != float(trial['weight']):
            raise ValueError('resume configuration, source, data or weight differs')
        history, partial = state['history'], state['partial']
        best = state['best']
        if best is not None and (not (root / 'best.pt').is_file() or adapters.digest(root / 'best.pt') != state['best_sha256']):
            raise ValueError('best checkpoint missing or changed')
    else:
        root.mkdir(parents=True, exist_ok=False)
        trainer = GeometryTrainer(model, training, data['train'], device=dev, weight=trial['weight'], revision=adapters.revision(), provenance=provenance)
        history, partial, best = [], {'n': 0, 'loss': 0., 'reconstruction': 0., 'radial_original': 0., 'radial_normalized': 0.}, None
        config = {'binding': binding, 'matrix': matrix, 'revision': adapters.revision(), 'python': platform.python_version(),
                  'cuda_runtime': torch.version.cuda, 'device': str(dev),
                  'gpu_name': torch.cuda.get_device_name(dev) if dev.type == 'cuda' else None,
                  'gpu_total_bytes': torch.cuda.get_device_properties(dev).total_memory if dev.type == 'cuda' else None,
                  'deterministic_algorithms': True, 'cublas_workspace_config': os.environ['CUBLAS_WORKSPACE_CONFIG'],
                  'selection': 'minimum validation original-unit latent MSE; first epoch then trial index wins ties',
                  'normalization': {'mean': float(trainer.model.delta_mean), 'std': float(trainer.model.delta_std)},
                  'limitations': 'declared provenance; separate semantic review/test custody; cooperative cap only'}
        atomic_json(root / 'config.json', config)
    started = time.monotonic()
    best_sha = trainer.metadata.get('geometry_run', {}).get('best_sha256')
    status = 'complete'
    def snapshot():
        trainer.metadata['geometry_run'] = {'binding': binding, 'history': history, 'partial': partial,
                                            'best': best, 'best_sha256': best_sha}
    try:
        while len(history) < trial['epochs']:
            while trainer.epoch == len(history):
                if time.monotonic() - started >= trial['wall_seconds_cap']:
                    raise TimeoutError('cooperative wall cap reached')
                n = min(training.batch_size, len(trainer.data[0]) - trainer.cursor)
                metrics = trainer.train_step()
                partial['n'] += n
                for name in ('loss', 'reconstruction', 'radial_original', 'radial_normalized'):
                    partial[name] += n * metrics[name]
            if trainer.epoch != len(history) + 1:
                raise ValueError('invalid checkpoint epoch/history state')
            if time.monotonic() - started >= trial['wall_seconds_cap']:
                raise TimeoutError('cooperative wall cap reached')
            val = trainer.evaluate_mse(data['validation'], seed=trial['eval_seed'])
            if not math.isfinite(val):
                raise FloatingPointError('nonfinite validation MSE')
            row = {'epoch': trainer.epoch, 'step': trainer.step, 'validation_mse': val,
                   'train': {key: value / partial['n'] for key, value in partial.items() if key != 'n'},
                   'train_examples': partial['n']}
            history.append(row)
            partial = {'n': 0, 'loss': 0., 'reconstruction': 0., 'radial_original': 0., 'radial_normalized': 0.}
            if best is None or val < best:
                best = val
                snapshot()
                atomic_checkpoint(trainer, root / 'best.pt')
                best_sha = adapters.digest(root / 'best.pt')
            snapshot()
            atomic_checkpoint(trainer, root / 'last.pt')
            atomic_json(root / 'metrics.json', {'status': 'running', 'epochs': history, 'best_validation_mse': best})
    except TimeoutError:
        status = 'time_cap_reached'
        snapshot()
        atomic_checkpoint(trainer, root / 'last.pt')
    except Exception:
        status = 'failed'
        raise
    finally:
        if dev.type == 'cuda':
            torch.cuda.synchronize(dev)
        result = {'status': status, 'epochs': history, 'best_validation_mse': best,
                  'best_checkpoint_sha256': best_sha, 'elapsed_seconds_this_invocation': time.monotonic() - started,
                  'peak_torch_allocated_bytes': torch.cuda.max_memory_allocated(dev) if dev.type == 'cuda' else None,
                  'peak_torch_reserved_bytes': torch.cuda.max_memory_reserved(dev) if dev.type == 'cuda' else None,
                  'external_gpu_peak': 'not measured', 'label': provenance['kind']}
        atomic_json(root / 'metrics.json', result)
    return result


def select_trials(paths):
    if len(paths) != 3:
        raise ValueError('exactly three trial directories required')
    rows = []
    for path in map(Path, paths):
        config, metrics = adapters.read_json(path / 'config.json'), adapters.read_json(path / 'metrics.json')
        binding = config['binding']
        if metrics['status'] != 'complete' or metrics['best_validation_mse'] is None:
            raise ValueError('all trials must be complete')
        if adapters.digest(path / 'best.pt') != metrics['best_checkpoint_sha256']:
            raise ValueError('checkpoint hash mismatch')
        rows.append((path, config, metrics, binding))
    reference = rows[0][3]
    for _, config, _, binding in rows:
        for key in ('matrix_sha256', 'train_tensor_sha256', 'validation_tensor_sha256', 'provenance', 'source_sha256', 'device_type', 'torch_version'):
            if binding[key] != reference[key]:
                raise ValueError('incompatible trials')
        if json_hash(config['matrix']) != reference['matrix_sha256']:
            raise ValueError('matrix hash mismatch')
        index = binding['trial_index']
        if spec(config['matrix'], index)[0] != binding['trial']:
            raise ValueError('trial config mismatch')
    if {row[3]['trial_index'] for row in rows} != {0, 1, 2}:
        raise ValueError('trial indices 0, 1, 2 required')
    ordered = sorted(rows, key=lambda row: row[3]['trial_index'])
    if [row[3]['trial']['weight'] for row in ordered] != [0, 0.1, 1]:
        raise ValueError('weights must be 0, 0.1, 1 in index order')
    without_weight = [{k: v for k, v in row[3]['trial'].items() if k != 'weight'} for row in ordered]
    if any(t != without_weight[0] for t in without_weight[1:]):
        raise ValueError('trials must differ only in weight')
    winner = min(ordered, key=lambda row: row[2]['best_validation_mse'])
    return {'trial_index': winner[3]['trial_index'], 'weight': winner[3]['trial']['weight'],
            'validation_mse': winner[2]['best_validation_mse'], 'checkpoint': str(winner[0] / 'best.pt'),
            'checkpoint_sha256': winner[2]['best_checkpoint_sha256'], 'selection': 'validation MSE; first trial on ties',
            'label': winner[2]['label']}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest='command', required=True)
    run = subs.add_parser('run')
    run.add_argument('--mode', required=True, choices=('real', 'synthetic-fixture'))
    run.add_argument('--data', required=True)
    run.add_argument('--config', required=True)
    run.add_argument('--trial', required=True, type=int)
    run.add_argument('--output', required=True)
    run.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    run.add_argument('--resume', action='store_true')
    select = subs.add_parser('select')
    select.add_argument('runs', nargs=3)
    args = parser.parse_args()
    if args.command == 'select':
        result = select_trials(args.runs)
    else:
        data, provenance = adapters.load_real_export(args.data) if args.mode == 'real' else adapters.load_fixture(args.data)
        result = run_trial(adapters.read_json(args.config), args.trial, data, provenance, args.output, device=args.device, resume=args.resume)
    print(json.dumps(result, sort_keys=True))


if __name__ == '__main__':
    main()
