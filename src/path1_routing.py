"""Path 1: bounded token-routing plan, profiling, and offline Kaggle staging.

This code never submits a job. Real inputs are supplier-declared and must be
independently reviewed; validation MSE is checkpoint selection, not VQA.
"""
from __future__ import annotations

import argparse
import base64
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import time

import torch

from . import build_mapper_kaggle, build_token_routing_kaggle, mapper_sweep, token_routing
from .mapper_training import MapperTrainer
from .production_mappers import create_mapper


def plan(config, data, provenance):
    if set(config) != {'schema', 'status', 'base_model', 'token_dim', 'heads', 'training',
                       'epochs', 'eval_seed', 'sample_steps', 'wall_seconds_cap'}:
        raise ValueError('invalid Path 1 configuration fields')
    if config['schema'] != 'path1-routing-v1' or config['sample_steps'] != 1:
        raise ValueError('invalid Path 1 schema or sampling')
    train = data['train']
    expected = (train[0].shape[1], train[1].shape[1], train[3].shape[2])
    declared = (config['base_model']['channels'], config['base_model']['text_dim'], config['token_dim'])
    if expected != declared:
        raise ValueError(f'configured dimensions {declared} differ from sidecar/export {expected}')
    matrix = token_routing.stage_a_matrix(config['base_model'], config['training'], epochs=config['epochs'],
        eval_seed=config['eval_seed'], sample_steps=1, wall_seconds_cap=config['wall_seconds_cap'],
        token_dim=config['token_dim'], heads=config['heads'])
    matrix['dimension_source'] = {'kind': 'verified_export_and_sidecar', 'provenance': provenance}
    matrix['notes'] = 'Path 1 exploratory MSE checkpoints; VQA selection and frozen test are separate.'
    return matrix


def control_matrix(matrix):
    """No-prompt is a fresh training run with identical architecture and budget."""
    first = matrix['trials'][0]
    trial = {**first, 'model': {**first['model'], 'no_prompt': True}, 'training': dict(first['training'])}
    result = {'schema': 'mapper-sweep-v1', 'trials': [trial], 'dimension_source': matrix['dimension_source'],
              'notes': 'Path 1 independently trained no-prompt control; not an inference-time ablation.'}
    mapper_sweep.trial_spec(result, 0)
    return result


def profile(matrix, data, index, device):
    """One training batch only; callers must not treat its loss as a result."""
    if device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable')
    _, config, training = mapper_sweep.trial_spec(matrix, index)
    model = create_mapper(config, training.seed)
    counts = sum(p.numel() for p in model.parameters())
    del model
    trial_data = data['train'] if config.routing_blocks else data['train'][:3]
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    if device == 'cuda' and os.environ['CUBLAS_WORKSPACE_CONFIG'] not in (':4096:8', ':16:8'):
        raise RuntimeError('invalid deterministic CUDA workspace')
    torch.use_deterministic_algorithms(True, warn_only=True)
    if device == 'cuda':
        torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    trainer = MapperTrainer(config, training, trial_data, device=device)
    trainer.train_step()
    if device == 'cuda':
        torch.cuda.synchronize()
    return {'label': 'one batch feasibility only; not a research result', 'trial': index,
            'config': asdict(config), 'training': asdict(training), 'parameters': counts,
            'device': device, 'gpu': torch.cuda.get_device_name() if device == 'cuda' else None,
            'gpu_total_bytes': torch.cuda.get_device_properties(0).total_memory if device == 'cuda' else None,
            'torch_version': str(torch.__version__), 'cuda_runtime': torch.version.cuda,
            'elapsed_seconds_including_setup': time.monotonic() - start,
            'peak_allocated_bytes': torch.cuda.max_memory_allocated() if device == 'cuda' else None,
            'peak_reserved_bytes': torch.cuda.max_memory_reserved() if device == 'cuda' else None,
            'external_gpu_peak': 'not measured', 'revision': mapper_sweep.revision()}


def stage(destination, *, kind, owner, run_tag, export_source, export_mount,
          auxiliary_source, auxiliary_mount, matrix_path=None, trial=None, watchdog_seconds=1800):
    """Use existing GPU-only offline builder; additionally support independent no-prompt."""
    if kind not in ('sidecar', 'trial', 'control', 'profile'):
        raise ValueError('kind must be sidecar, trial, control or profile')
    if kind == 'control' and trial is not None:
        raise ValueError('control does not take a trial index')
    kwargs = dict(owner=owner, run_tag=run_tag, export_source=export_source, export_mount=export_mount,
                  auxiliary_source=auxiliary_source, auxiliary_mount=auxiliary_mount,
                  watchdog_seconds=watchdog_seconds)
    # Builder validates both dataset mounts, budget, matrix and embedded code hashes.
    if kind == 'profile' and (type(trial) is not int or trial not in (0, 1, 2)):
        raise ValueError('profile requires trial 0, 1 or 2')
    kind_for_builder = 'trial' if kind in ('control', 'profile') else kind
    hashes = build_token_routing_kaggle.build(destination, kind=kind_for_builder,
        matrix_path=matrix_path, trial=0 if kind == 'control' else trial, **kwargs)
    if kind == 'sidecar':
        return hashes
    path = Path(destination) / 'token_trial.ipynb'
    notebook = json.loads(path.read_text())
    values = {}
    exec(''.join(notebook['cells'][1]['source']), values)
    if kind == 'control':
        control = control_matrix(mapper_sweep.read_json(matrix_path))
        raw = (json.dumps(control, indent=2, sort_keys=True, allow_nan=False) + '\n').encode()
        values['FILES']['matrix.json'] = {'data': base64.b64encode(raw).decode(), 'sha256': hashlib.sha256(raw).hexdigest()}
        hashes['matrix.json'] = values['FILES']['matrix.json']['sha256']
    elif kind == 'profile':
        raw = Path(__file__).read_bytes()
        values['FILES']['src/path1_routing.py'] = {'data': base64.b64encode(raw).decode(), 'sha256': hashlib.sha256(raw).hexdigest()}
        hashes['src/path1_routing.py'] = values['FILES']['src/path1_routing.py']['sha256']
        # path1_routing imports the offline builder and its dependencies.
        for name in ('build_token_routing_kaggle.py', 'build_mapper_kaggle.py'):
            raw = Path(__file__).with_name(name).read_bytes()
            key = 'src/' + name
            values['FILES'][key] = {'data': base64.b64encode(raw).decode(), 'sha256': hashlib.sha256(raw).hexdigest()}
            hashes[key] = values['FILES'][key]['sha256']
    names = ('FILES', 'KIND', 'RUN_TAG', 'EXPORT_MOUNT', 'AUXILIARY_MOUNT', 'TRIAL', 'WATCHDOG_SECONDS', 'MAX_SIDECAR_BYTES')
    setup = ''.join(f'{name} = {values[name]!r}\n' for name in names)
    notebook['cells'][1] = build_mapper_kaggle.cell('code', setup, 'inputs')
    run = ''.join(notebook['cells'][2]['source'])
    old = "args = ['src.token_routing', '--mode', 'real', '--data', EXPORT_MOUNT, '--sidecar', AUXILIARY_MOUNT,"
    if old not in run:
        raise RuntimeError('upstream staging template changed')
    if kind == 'control':
        new = "args = ['src.mapper_sweep', '--mode', 'real', '--data', EXPORT_MOUNT,"
        overview = ('# Path 1 independently trained no-prompt control\n\nReal export only; GPU required. '
                    'Fresh M1, matched update budget; validation MSE checkpoints, no VQA selection. '
                    'The attached token sidecar is not read by this control. No submission is performed.\n')
        run = run.replace(old, new)
    elif kind == 'trial':
        overview = '# Path 1 token routing trial\n\nReal export only; GPU required. Validation MSE checkpoints, not VQA architecture selection.\n'
    else:
        old_args = old + "\n                '--config', str(code / 'matrix.json'), '--trial', str(TRIAL), '--output', str(root / 'trial'), '--device', 'cuda']"
        new_args = ("args = ['src.path1_routing', 'profile-matrix', '--data', EXPORT_MOUNT, '--sidecar', AUXILIARY_MOUNT, "
                    "'--matrix', str(code / 'matrix.json'), '--trial', str(TRIAL), '--output', str(root / 'profile.json'), '--device', 'cuda']")
        if old_args not in run:
            raise RuntimeError('upstream trial template changed')
        run = run.replace(old_args, new_args)
        overview = '# Path 1 GPU single-batch feasibility profile\n\nNo training study or validation scoring is performed.\n'
    # A candidate matrix is bound to exact export and sidecar provenance. Check
    # that binding inside the GPU job before any trial/control starts.
    guard = ("from src import mapper_sweep, token_routing\n"
             "matrix = mapper_sweep.read_json(code / 'matrix.json')\n"
             "_, provenance = token_routing.load_sidecar(EXPORT_MOUNT, AUXILIARY_MOUNT, mode='real')\n"
             "if matrix.get('dimension_source', {}).get('provenance') != provenance:\n"
             "    raise ValueError('matrix provenance differs from mounted inputs')\n")
    if kind == 'control':
        guard = ("from src import mapper_sweep\n"
                 "matrix = mapper_sweep.read_json(code / 'matrix.json')\n"
                 "_, provenance = mapper_sweep.load_real_export(EXPORT_MOUNT)\n"
                 "declared = dict(matrix.get('dimension_source', {}).get('provenance', {}))\n"
                 "declared.pop('token_sidecar_sha256', None)\n"
                 "if declared != provenance:\n"
                 "    raise ValueError('matrix provenance differs from mounted export')\n")
    guard = "sys.path.insert(0, str(code))\n" + guard
    run = run.replace("    if KIND == 'sidecar':", ''.join('    ' + line + '\n' for line in guard.splitlines()) + "    if KIND == 'sidecar':")
    notebook['cells'][2] = build_mapper_kaggle.cell('code', run, 'run')
    notebook['cells'][0] = build_mapper_kaggle.cell('markdown', overview, 'overview')
    path.write_text(json.dumps(notebook, indent=1) + '\n')
    return hashes


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='action', required=True)
    for action in ('plan', 'profile'):
        q = sub.add_parser(action)
        q.add_argument('--data', required=True)
        q.add_argument('--sidecar', required=True)
        q.add_argument('--mode', choices=('real', 'synthetic-fixture'), required=True)
        q.add_argument('--config', required=True)
        q.add_argument('--output', required=True)
        if action == 'profile':
            q.add_argument('--trial', type=int, choices=(0, 1, 2), required=True)
            q.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    q = sub.add_parser('profile-matrix')
    for name in ('data', 'sidecar', 'matrix', 'output'):
        q.add_argument('--' + name, required=True)
    q.add_argument('--trial', type=int, choices=(0, 1, 2), required=True)
    q.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    q = sub.add_parser('stage')
    q.add_argument('--kind', choices=('sidecar', 'trial', 'control', 'profile'), required=True)
    for name in ('destination', 'owner', 'run-tag', 'export-source', 'export-mount', 'auxiliary-source', 'auxiliary-mount'):
        q.add_argument('--' + name, required=True)
    q.add_argument('--matrix-path')
    q.add_argument('--trial', type=int, choices=(0, 1, 2))
    q.add_argument('--watchdog-seconds', type=int, default=1800)
    a = p.parse_args()
    if a.action == 'stage':
        args = vars(a).copy(); args.pop('action')
        print(json.dumps(stage(**args), sort_keys=True))
        return
    mode = 'real' if a.action == 'profile-matrix' else a.mode
    data, provenance = token_routing.load_sidecar(a.data, a.sidecar, mode=mode)
    if a.action == 'profile-matrix':
        matrix = mapper_sweep.read_json(a.matrix)
        build_token_routing_kaggle.validate_matrix(matrix, 3600)
        if matrix.get('dimension_source', {}).get('provenance') != provenance:
            raise ValueError('matrix provenance differs from mounted inputs')
        input_file = a.matrix
    else:
        matrix = plan(mapper_sweep.read_json(a.config), data, provenance)
        input_file = a.config
    result = matrix if a.action == 'plan' else profile(matrix, data, a.trial, a.device)
    if a.action in ('profile', 'profile-matrix'):
        result['provenance'] = provenance
        result['config_sha256'] = mapper_sweep.digest(input_file)
        result['source_sha256'] = {name: mapper_sweep.digest(Path(__file__).with_name(name)) for name in
            ('path1_routing.py', 'token_routing.py', 'mapper_sweep.py', 'mapper_training.py', 'production_mappers.py')}
    with Path(a.output).open('x', encoding='utf-8') as f:
        json.dump(result, f, sort_keys=True, indent=2, allow_nan=False); f.write('\n')


if __name__ == '__main__':
    main()
