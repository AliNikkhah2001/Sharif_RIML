"""One independently scheduled mapper trial, with validation-only checkpoint selection.

Real exports and synthetic fixtures use separate explicit schemas. Real-export
provenance is supplier-declared, not independently verified by these checks.
No test data are accepted or opened by this runner.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import tempfile
import math
import os
from pathlib import Path
import platform
import re
import shutil
import signal
import subprocess
import sys
import time
import warnings

import torch
from safetensors.torch import load_file

try:
    from .mapper_training import MapperTrainer, TrainingConfig, _check_data, _fingerprint, runtime_metadata
    from .production_mappers import MapperConfig
    from .teacher_dataset import expected_records
except ImportError:
    from mapper_training import MapperTrainer, TrainingConfig, _check_data, _fingerprint, runtime_metadata
    from production_mappers import MapperConfig
    from teacher_dataset import expected_records


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def read_json(path):
    with Path(path).open(encoding='utf-8') as stream:
        return json.load(stream)


def write_json(path, value):
    path = Path(path)
    text = json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n'
    fd, temporary = tempfile.mkstemp(prefix='.json-', dir=path.parent)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def load_fixture(root):
    """Read explicit train/validation fixture tensors, never test tensors.

    Manifest: schema, prompts (id, text, split, group_id, noise_seeds),
    files (train/validation SHA-256). File rows follow manifest order expanded
    by seed order. A fixture is never proof of real provenance or review.
    """
    root = Path(root)
    manifest = read_json(root / 'manifest.json')
    if manifest.get('schema') != 'mapper-synthetic-fixture-v1':
        raise ValueError('only explicitly synthetic fixture manifests are supported')
    rows = manifest.get('prompts')
    if not isinstance(rows, list) or any(row.get('split') not in ('train', 'validation') for row in rows):
        raise ValueError('fixture manifest must contain only train and validation prompts; no test data')
    expected_records(manifest)  # exact/normalized text, prompt, group and seed checks
    data = {}
    for split in ('train', 'validation'):
        path = root / (split + '.safetensors')
        if digest(path) != manifest.get('files', {}).get(split):
            raise ValueError(f'{split} fixture hash mismatch')
        tensors = load_file(str(path), device='cpu')
        if set(tensors) != {'initial_latent', 'prompt_embedding', 'optimized_latent'}:
            raise ValueError(f'{split} tensor names do not match')
        count = sum(len(row['noise_seeds']) for row in rows if row['split'] == split)
        z, text, target = (tensors[k] for k in ('initial_latent', 'prompt_embedding', 'optimized_latent'))
        if count < 1 or any(x.shape[0] != count for x in (z, text, target)):
            raise ValueError(f'{split} row count mismatch')
        data[split] = (z, text, target)
    return data, {'kind': 'synthetic_fixture_not_research', 'manifest_sha256': digest(root / 'manifest.json'),
                  'file_sha256': dict(manifest['files'])}


def load_real_export(root):
    """Load the separate real export schema; provenance is an exporter claim.

    Train and validation records alone are inspected. Test isolation, semantic
    disjointness, authenticity and teacher correctness cannot be proved here.
    """
    root = Path(root)
    manifest_path = root / 'manifest.json'
    manifest = read_json(manifest_path)
    if not isinstance(manifest, dict) or set(manifest) != {'schema', 'prompts', 'files', 'provenance'}:
        raise ValueError('real manifest must contain exactly schema, prompts, files, provenance')
    if manifest['schema'] != 'mapper-real-export-v1':
        raise ValueError('real export requires mapper-real-export-v1 schema')
    rows = manifest['prompts']
    if not isinstance(rows, list) or not rows or any(not isinstance(r, dict) or r.get('split') not in ('train', 'validation') for r in rows):
        raise ValueError('real manifest must contain only train and validation prompts; no test data')
    expected_records(manifest)
    provenance = manifest['provenance']
    fields = {'source', 'teacher', 'text_encoder', 'split'}
    if not isinstance(provenance, dict) or set(provenance) != fields:
        raise ValueError('real provenance requires source, teacher, text_encoder and split objects')
    for field in fields:
        value = provenance[field]
        if not isinstance(value, dict) or not value or any(not isinstance(k, str) or not k.strip() for k in value):
            raise ValueError(f'nonempty {field} provenance object required')
    # Minimum auditable identifiers, not authenticity or correctness verification.
    required = {'source': ('name', 'revision'), 'teacher': ('name', 'revision', 'configuration'),
                'text_encoder': ('name', 'revision', 'pooling'), 'split': ('design',)}
    for section, names in required.items():
        for name in names:
            value = provenance[section].get(name)
            if name == 'configuration':
                if not isinstance(value, dict) or not value:
                    raise ValueError('teacher configuration must be a nonempty JSON object')
            elif not isinstance(value, str) or not value.strip():
                raise ValueError(f'nonempty {section}.{name} required')
    json.dumps(provenance, allow_nan=False)  # reject non-finite metadata
    files = manifest['files']
    if not isinstance(files, dict) or set(files) != {'train', 'validation'}:
        raise ValueError('files must contain exactly train and validation hashes; no test data')
    if any(not isinstance(value, str) or not re.fullmatch(r'[0-9a-f]{64}', value) for value in files.values()):
        raise ValueError('files must contain lowercase SHA-256 hex digests')
    data = {}
    for split in ('train', 'validation'):
        path = root / (split + '.safetensors')
        if digest(path) != files[split]:
            raise ValueError(f'{split} real export hash mismatch')
        tensors = load_file(str(path), device='cpu')
        # Detect replacement during the load; hashes are not authentication.
        if digest(path) != files[split]:
            raise ValueError(f'{split} real export changed during loading')
        if set(tensors) != {'initial_latent', 'prompt_embedding', 'optimized_latent'}:
            raise ValueError(f'{split} tensor names do not match')
        z, text, target = (tensors[k] for k in ('initial_latent', 'prompt_embedding', 'optimized_latent'))
        count = sum(len(row['noise_seeds']) for row in rows if row['split'] == split)
        if count < 1 or any(x.ndim == 0 or x.shape[0] != count for x in (z, text, target)):
            raise ValueError(f'{split} row count mismatch')
        if z.ndim != 4 or min(z.shape) < 1 or target.shape != z.shape or text.ndim != 2 or text.shape[1] < 1:
            raise ValueError(f'{split} invalid tensor shapes')
        if any(x.dtype != torch.float32 or not torch.isfinite(x).all() for x in (z, text, target)):
            raise ValueError(f'{split} tensors must be finite float32')
        offset = 0
        for row in (r for r in rows if r['split'] == split):
            n = len(row['noise_seeds'])
            if not torch.equal(text[offset:offset + n], text[offset:offset + 1].expand(n, -1)):
                raise ValueError(f'{split} inconsistent embeddings for prompt {row["id"]}')
            offset += n
        data[split] = (z, text, target)
    if data['train'][0].shape[1:] != data['validation'][0].shape[1:] or data['train'][1].shape[1:] != data['validation'][1].shape[1:]:
        raise ValueError('train and validation tensor shapes differ')
    return data, {'kind': 'real_teacher_export_supplier_declared', 'manifest_sha256': digest(manifest_path),
                  'file_sha256': dict(files), 'declared_provenance': provenance,
                  'verification_limitations': 'Hashes and exact/group checks do not establish authenticity, teacher correctness, semantic disjointness, independent review or test custody.'}


def trial_spec(matrix, index):
    if matrix.get('schema') != 'mapper-sweep-v1' or not isinstance(matrix.get('trials'), list):
        raise ValueError('invalid sweep configuration')
    if type(index) is not int or index < 0 or index >= len(matrix['trials']):
        raise ValueError('trial index out of range')
    trial = matrix['trials'][index]
    allowed = {'model', 'training', 'epochs', 'eval_seed', 'sample_steps', 'wall_seconds_cap', 'snapshot_every_steps'}
    if not set(trial) <= allowed or not {'model', 'training', 'epochs', 'eval_seed', 'sample_steps', 'wall_seconds_cap'} <= set(trial):
        raise ValueError('invalid trial fields')
    model, training = MapperConfig(**trial['model']), TrainingConfig(**trial['training'])
    for k in ('epochs', 'sample_steps'):
        if type(trial[k]) is not int or trial[k] < 1:
            raise ValueError(f'{k} must be a positive integer')
    if 'snapshot_every_steps' in trial and (type(trial['snapshot_every_steps']) is not int or trial['snapshot_every_steps'] < 1):
        raise ValueError('snapshot_every_steps must be a positive integer')
    if trial['sample_steps'] > model.diffusion_steps:
        raise ValueError('sample_steps exceeds diffusion_steps')
    if type(trial['eval_seed']) is not int or not 0 <= trial['eval_seed'] <= 2**63 - 1:
        raise ValueError('invalid evaluation seed')
    cap = trial['wall_seconds_cap']
    if isinstance(cap, bool) or not isinstance(cap, (int, float)) or not math.isfinite(cap) or cap <= 0:
        raise ValueError('wall_seconds_cap must be positive and finite')
    return trial, model, training


def revision():
    try:
        return subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=Path(__file__).resolve().parents[1],
                              capture_output=True, text=True, check=True, timeout=5).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return 'unknown'


class MetricLogger:
    """Flush JSONL on every record; optionally mirror scalars to TensorBoard."""
    def __init__(self, root, mode):
        if mode not in ('auto', 'required', 'off'):
            raise ValueError('tensorboard mode must be auto, required or off')
        self.writer = None
        self.stream = None
        if mode != 'off':
            try:
                from torch.utils.tensorboard import SummaryWriter
                self.writer = SummaryWriter(log_dir=str(Path(root) / 'tensorboard'))
            except Exception as exc:
                if mode == 'required':
                    raise RuntimeError('TensorBoard is required; install the tensorboard dependency '
                                       'and repair its runtime if necessary') from exc
                warnings.warn(f'TensorBoard unavailable or failed to initialize ({type(exc).__name__}); '
                              'using flushed metrics.jsonl instead. Install or repair tensorboard '
                              'to enable event logging.', RuntimeWarning)
        try:
            self.stream = (Path(root) / 'metrics.jsonl').open('a', encoding='utf-8')
        except Exception:
            if self.writer is not None:
                self.writer.close()
            raise

    def log(self, kind, step, values):
        record = {'kind': kind, 'step': step, **values}
        self.stream.write(json.dumps(record, sort_keys=True, allow_nan=False) + '\n')
        self.stream.flush()
        if self.writer is not None:
            for name, value in values.items():
                self.writer.add_scalar(f'{kind}/{name}', value, step)
            self.writer.flush()

    def close(self):
        try:
            if self.writer is not None:
                self.writer.close()
        finally:
            self.stream.close()


def run_trial(matrix, index, data, provenance, output, *, device='cpu', tensorboard='auto',
              resume_from=None, stop_requested=None, progress=False):
    """Train one trial; internal API expects prevalidated non-test splits.

    Input adapters validate visible train/validation only; provenance is declared.
    Cooperative wall cap checked at step/validation boundaries; not a hard stop.
    """
    if provenance.get('kind') not in ('synthetic_fixture_not_research', 'real_teacher_export_supplier_declared'):
        raise ValueError('unknown data provenance label')
    trial, model_config, train_config = trial_spec(matrix, index)
    if set(data) != {'train', 'validation'}:
        raise ValueError('only train and validation data are accepted')
    _check_data(data['train'], model_config)
    _check_data(data['validation'], model_config)
    if data['train'][0].shape[1:] != data['validation'][0].shape[1:]:
        raise ValueError('train and validation latent shapes differ')
    dev = torch.device(device)
    if dev.type not in ('cpu', 'cuda', 'mps'):
        raise ValueError('device must be cpu, cuda or mps')
    if dev.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable')
    if dev.type == 'mps' and not (getattr(torch.backends, 'mps', None) and torch.backends.mps.is_available()):
        raise RuntimeError('MPS requested but unavailable')
    # Set before CUDA initialization; unsupported operations fail rather than silently vary.
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    torch.use_deterministic_algorithms(dev.type != 'mps', warn_only=True)
    if dev.type == 'cuda' and os.environ['CUBLAS_WORKSPACE_CONFIG'] not in (':4096:8', ':16:8'):
        raise RuntimeError('CUBLAS_WORKSPACE_CONFIG must be :4096:8 or :16:8 for deterministic CUDA')
    if dev.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(dev)
    root = Path(output)
    started = time.monotonic()
    rev = revision()
    sources = {name: digest(Path(__file__).with_name(name)) for name in
               ('mapper_sweep.py', 'mapper_training.py', 'production_mappers.py', 'teacher_dataset.py', 't2i_prompt_manifest.py', 'token_routing.py')}
    hardware = {'device': str(dev), 'python': platform.python_version(), 'torch': str(torch.__version__),
                'cuda_runtime': torch.version.cuda, 'gpu_name': torch.cuda.get_device_name(dev) if dev.type == 'cuda' else None,
                'gpu_total_bytes': torch.cuda.get_device_properties(dev).total_memory if dev.type == 'cuda' else None}
    identity = {'trial_index': index, 'matrix': matrix, 'provenance': provenance,
                'validation_hash': _fingerprint(data['validation']), 'source_sha256': sources,
                'runtime': runtime_metadata(dev), 'cublas_workspace_config': os.environ['CUBLAS_WORKSPACE_CONFIG']}
    history, losses, best_bytes = [], [], None
    best = math.inf
    if resume_from is not None:
        # Verify the detached hash before loading. Checkpoints are trusted-only;
        # a checksum is not authentication against a malicious producer.
        previous = Path(resume_from)
        candidates = sorted((previous / 'snapshots').glob('step-*'), reverse=True) if (previous / 'snapshots').is_dir() else [previous]
        raw = None
        for candidate in candidates:
            try:
                manifest = read_json(candidate / 'checkpoint.json')
                candidate_bytes = (candidate / 'last.pt').read_bytes()
                if hashlib.sha256(candidate_bytes).hexdigest() == manifest.get('sha256'):
                    raw = candidate_bytes
                    break
            except (OSError, ValueError):
                continue
        if raw is None:
            raise ValueError('resume checkpoint hash mismatch or no complete snapshot')
        payload = torch.load(io.BytesIO(raw), map_location='cpu', weights_only=True)
        state = payload.get('extra')
        if not isinstance(state, dict) or state.get('schema') != 'mapper-resume-v1' or state.get('identity') != identity:
            raise ValueError('resume identity differs: config, data, source or runtime')
        trainer = MapperTrainer.load(io.BytesIO(raw), data['train'], device=dev)
        history, losses, best_bytes = state['history'], state['losses'], state['best_bytes']
        best = state['best'] if state['best'] is not None else math.inf
    else:
        trainer = MapperTrainer(model_config, train_config, data['train'], device=dev, revision=rev, provenance=provenance)
        trainer.metadata['trial'] = trial
        trainer.metadata['trial_index'] = index
        trainer.metadata['source_sha256'] = sources
        trainer.metadata['seeds']['validation'] = trial['eval_seed']
        trainer.metadata['determinism'] = {'algorithms': True, 'cublas_workspace_config': os.environ['CUBLAS_WORKSPACE_CONFIG']}
    root.mkdir(parents=True, exist_ok=False)
    if best_bytes is not None:
        (root / 'best.pt').write_bytes(best_bytes)
    write_json(root / 'config.json', {'trial_index': index, 'trial': trial, 'matrix': matrix,
                                    'provenance': provenance, 'revision': rev, 'source_sha256': sources,
                                    'hardware': hardware, 'runtime': identity['runtime'], 'deterministic_algorithms': True,
                                    'cublas_workspace_config': os.environ['CUBLAS_WORKSPACE_CONFIG'],
                                    'selection': 'minimum validation latent MSE; first epoch wins ties; M2 standard-normal prior sample',
                                    'limitations': 'cooperative wall cap only; external stop and test custody required'})
    z, _, target = data['validation'][:3]
    baseline = float((z.detach().cpu().double() - target.detach().cpu().double()).square().mean())
    status = 'complete'
    def checkpoint():
        trainer.save(root / 'last.pt', extra={'schema': 'mapper-resume-v1', 'identity': identity,
                     'history': history, 'losses': losses, 'best': best if math.isfinite(best) else None,
                     'best_bytes': best_bytes})
        write_json(root / 'checkpoint.json', {'schema': 'mapper-checkpoint-v1', 'sha256': digest(root / 'last.pt'),
                                              'step': trainer.step, 'epoch': trainer.epoch})
    # Only commit the digest after the checkpoint. A hard stop between them is
    # detectable, but the previous pair would be lost: retain immutable snapshots.
    snapshot_every = max(1, int(trial.get('snapshot_every_steps', 1)))
    def snapshot(*, force: bool = False):
        # Throttle last.pt writes: the resume payload embeds best_bytes and can be
        # tens of MB, so per-step checkpoints exhaust constrained volumes.
        if not force and trainer.step % snapshot_every != 0:
            return
        checkpoint()
        snap = root / 'snapshots'
        snap.mkdir(exist_ok=True)
        name = f'step-{trainer.step:012d}-validated-{len(history):06d}'
        target_dir = snap / name
        if not target_dir.exists():
            target_dir.mkdir()
            # Prefer hardlink to avoid doubling disk use; fall back to copy.
            try:
                os.link(root / 'last.pt', target_dir / 'last.pt')
            except OSError:
                shutil.copy2(root / 'last.pt', target_dir / 'last.pt')
            shutil.copy2(root / 'checkpoint.json', target_dir / 'checkpoint.json')
            # Keep the newest and previous complete pair for interruption recovery.
            complete = sorted(p for p in snap.glob('step-*') if (p / 'checkpoint.json').is_file())
            for obsolete in complete[:-2]:
                shutil.rmtree(obsolete)
    snapshot(force=True)  # Initial state exists even if optional logging cannot start.
    logger = MetricLogger(root, tensorboard)
    bar = None
    if progress:
        try:
            from tqdm.auto import tqdm
            batches = math.ceil(len(data['train'][0]) / train_config.batch_size)
            bar = tqdm(total=trial['epochs'] * batches, initial=trainer.step, desc='Training batches', unit='batch')
        except ImportError:
            pass
    try:
        while len(history) < trial['epochs']:
            while trainer.epoch == len(history):
                if (stop_requested and stop_requested()) or time.monotonic() - started >= trial['wall_seconds_cap']:
                    raise TimeoutError('cooperative stop requested')
                train_metrics = trainer.train_step()
                losses.append(train_metrics['loss'])
                snapshot()
                logger.log('train', trainer.step, train_metrics)
                if bar is not None:
                    bar.update(1)
                if progress:
                    print(f'train epoch={trainer.epoch + (trainer.permutation is not None)} step={trainer.step} loss={train_metrics["loss"]:.6g}', flush=True)
            if (stop_requested and stop_requested()) or time.monotonic() - started >= trial['wall_seconds_cap']:
                raise TimeoutError('cooperative stop requested')
            val = trainer.evaluate_mse(data['validation'], seed=trial['eval_seed'],
                                       sample_steps=trial['sample_steps'], prior_mean=False)
            if not math.isfinite(val):
                raise FloatingPointError('nonfinite validation MSE')
            row = {'epoch': trainer.epoch, 'step': trainer.step, 'train_loss_batch_mean': sum(losses) / len(losses),
                   'validation_mse': val, 'identity_validation_mse': baseline,
                   'elapsed_seconds': time.monotonic() - started}
            history.append(row)
            losses = []
            if val < best:
                best = val
                trainer.save(root / 'best.pt')
                best_bytes = (root / 'best.pt').read_bytes()
            snapshot(force=True)
            logger.log('validation', trainer.step, {'mse': val, 'identity_mse': baseline,
                                                    'train_loss_batch_mean': row['train_loss_batch_mean']})
            if progress:
                print(f'validation epoch={trainer.epoch} mse={val:.6g} best={best:.6g}', flush=True)
    except TimeoutError:
        status = 'time_cap_reached'
    except Exception:
        status = 'failed'
        raise
    finally:
        if bar is not None:
            bar.close()
        logger.close()
        if dev.type == 'cuda':
            torch.cuda.synchronize(dev)
        result = {'status': status, 'epochs': history, 'best_validation_mse': best if math.isfinite(best) else None,
                  'best_checkpoint_sha256': hashlib.sha256(best_bytes).hexdigest() if best_bytes is not None else None,
                  'elapsed_seconds': time.monotonic() - started,
                  'peak_torch_allocated_bytes': torch.cuda.max_memory_allocated(dev) if dev.type == 'cuda' else None,
                  'peak_torch_reserved_bytes': torch.cuda.max_memory_reserved(dev) if dev.type == 'cuda' else None,
                  'external_gpu_peak': 'not measured', 'label': provenance.get('kind', 'unverified')}
        write_json(root / 'metrics.json', result)
        if history:
            try:
                import matplotlib
                matplotlib.use('Agg')
                import matplotlib.pyplot as plt
                fig, ax = plt.subplots()
                ax.plot([row['epoch'] for row in history], [row['validation_mse'] for row in history], label='validation MSE')
                ax.axhline(baseline, color='gray', linestyle='--', label='identity')
                ax.set(xlabel='Epoch', ylabel='Latent MSE', title='Validation checkpoint selection')
                ax.legend(); fig.tight_layout(); fig.savefig(root / 'validation-mse.png'); plt.close(fig)
            except ImportError:
                warnings.warn('matplotlib unavailable; validation plot not generated', RuntimeWarning)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=('synthetic-fixture', 'real'), required=True)
    parser.add_argument('--data', required=True, help='local real export or synthetic fixture directory')
    parser.add_argument('--config', required=True)
    parser.add_argument('--trial', required=True, type=int)
    parser.add_argument('--output', required=True, help='new, unique directory')
    parser.add_argument('--device', choices=('cpu', 'cuda', 'mps'), default='cuda')
    parser.add_argument('--tensorboard', choices=('auto', 'required', 'off'), default='auto',
                        help='auto mirrors to TensorBoard if installed; JSONL is always written')
    parser.add_argument('--resume-from', help='trusted previous trial output directory; output must be new')
    parser.add_argument('--progress', action='store_true', help='emit live training progress')
    args = parser.parse_args()
    stopped = False
    def request_stop(_signum, _frame):
        nonlocal stopped
        stopped = True
    signal.signal(signal.SIGTERM, request_stop)
    data, provenance = load_real_export(args.data) if args.mode == 'real' else load_fixture(args.data)
    result = run_trial(read_json(args.config), args.trial, data, provenance, args.output, device=args.device,
                       tensorboard=args.tensorboard, resume_from=args.resume_from,
                       stop_requested=lambda: stopped, progress=args.progress)
    print(json.dumps(result, sort_keys=True))


if __name__ == '__main__':
    main()
