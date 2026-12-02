"""Build offline, unsubmitted Kaggle sidecar or single Stage A trial bundles.

Inputs must be published/mounted separately; this builder does not submit jobs.
Use --help for required dataset sources, exact mounts and safety limits.
"""
from __future__ import annotations

import argparse
import base64
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import re

from . import build_mapper_kaggle, mapper_sweep

ROOT = Path(__file__).resolve().parents[1]
MODULES = (*build_mapper_kaggle.MODULES, 'token_sidecar_runner.py', 'token_stage_a_plan.py')


def validate_matrix(matrix, watchdog_seconds):
    if len(matrix.get('trials', [])) != 3:
        raise ValueError('exactly three Stage A trials required')
    trials = [mapper_sweep.trial_spec(matrix, i) for i in range(3)]
    configs = [asdict(t[1]) for t in trials]
    if [x['routing_blocks'] for x in configs] != [0, 1, 2] or any(x['kind'] != 'm1' or x['no_prompt'] for x in configs):
        raise ValueError('expected prompted M1 baseline and one/two routing blocks')
    shared = lambda t: {k: v for k, v in t.items() if k != 'model'}
    if any(shared(t[0]) != shared(trials[0][0]) for t in trials[1:]):
        raise ValueError('Stage A seeds and training budgets must match')
    backbone = lambda c: {k: v for k, v in c.items() if k not in ('routing_blocks', 'token_dim', 'attention_heads')}
    if any(backbone(c) != backbone(configs[0]) for c in configs[1:]):
        raise ValueError('Stage A backbone and other settings must match')
    if (configs[1]['token_dim'], configs[1]['attention_heads']) != (configs[2]['token_dim'], configs[2]['attention_heads']):
        raise ValueError('routing dimensions and heads must match')
    trial = trials[0][0]
    if trial['wall_seconds_cap'] > watchdog_seconds or trial['epochs'] > 100 or trials[0][2].batch_size > 32:
        raise ValueError('trial exceeds safety caps')
    return trials


def build(destination, *, kind, owner, run_tag, export_source, export_mount,
          auxiliary_source, auxiliary_mount, matrix_path=None, trial=None,
          watchdog_seconds=1800, max_sidecar_bytes=1073741824):
    if kind not in ('sidecar', 'trial'):
        raise ValueError('kind must be sidecar or trial')
    if not re.fullmatch(r'[a-zA-Z0-9_-]+', owner) or not re.fullmatch(r'[a-z0-9-]{1,20}', run_tag):
        raise ValueError('invalid owner or run tag')
    for source in (export_source, auxiliary_source):
        if not re.fullmatch(r'[a-zA-Z0-9_-]+/[a-zA-Z0-9_-]+', source):
            raise ValueError('dataset source must be owner/slug')
    for mount in (export_mount, auxiliary_mount):
        path = Path(mount)
        if not path.is_absolute() or not path.is_relative_to('/kaggle/input') or path == Path('/kaggle/input') or '..' in path.parts:
            raise ValueError('mount must be an absolute dataset path under /kaggle/input')
    if type(watchdog_seconds) is not int or not 1 <= watchdog_seconds <= 3600:
        raise ValueError('watchdog must be between 1 and 3600 seconds')
    if type(max_sidecar_bytes) is not int or not 1 <= max_sidecar_bytes <= 2147483648:
        raise ValueError('sidecar byte limit must be between 1 and 2 GiB')
    inputs = {'src/' + name: (ROOT / 'src' / name).read_bytes() for name in MODULES}
    if kind == 'trial':
        if matrix_path is None or type(trial) is not int or trial not in (0, 1, 2):
            raise ValueError('trial bundle requires matrix and trial index 0, 1 or 2')
        inputs['matrix.json'] = Path(matrix_path).read_bytes()
        validate_matrix(json.loads(inputs['matrix.json']), watchdog_seconds)
    elif matrix_path is not None or trial is not None:
        raise ValueError('sidecar bundle does not accept a matrix or trial')
    files = {name: {'data': base64.b64encode(raw).decode(), 'sha256': hashlib.sha256(raw).hexdigest()}
             for name, raw in inputs.items()}
    overview = '''# Offline token routing staging — unsubmitted

Requires the exact attached train/validation export and matching mounted auxiliary dataset.
Sidecar: auxiliary is the teacher's revision-matched SD-Turbo snapshot. Trial: auxiliary
is its verified token sidecar. No teacher generation or test records are opened.
Checkpoint selection is **minimum validation latent MSE**, not official VQA selection.
The three Stage A trials run separately with matched budgets and seeds. This is exploratory;
validation VQA ranking, profiling, test custody and statistical claims remain separate.
The wall watchdog is not a provider hard stop and output retention is not guaranteed.
'''
    setup = ('FILES = ' + repr(files) + '\nKIND = ' + repr(kind) + '\nRUN_TAG = ' + repr(run_tag)
             + '\nEXPORT_MOUNT = ' + repr(export_mount) + '\nAUXILIARY_MOUNT = ' + repr(auxiliary_mount)
             + '\nTRIAL = ' + repr(trial) + '\nWATCHDOG_SECONDS = ' + repr(watchdog_seconds)
             + '\nMAX_SIDECAR_BYTES = ' + repr(max_sidecar_bytes) + '\n')
    runner = r'''import base64, hashlib, os, shutil, signal, subprocess, sys, time, traceback
from pathlib import Path
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
root = Path('/kaggle/working') / ('token-routing-' + RUN_TAG)
root.mkdir(exist_ok=False)
code = root / 'code'; code.mkdir()
started = time.monotonic()
try:
    for name, item in FILES.items():
        raw = base64.b64decode(item['data'], validate=True)
        if hashlib.sha256(raw).hexdigest() != item['sha256']:
            raise ValueError('embedded hash mismatch: ' + name)
        path = code / name; path.parent.mkdir(parents=True, exist_ok=True); path.write_bytes(raw)
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable; no job started')
    if KIND == 'sidecar':
        args = ['src.token_sidecar_runner', '--export', EXPORT_MOUNT, '--model-root', AUXILIARY_MOUNT,
                '--output', str(root / 'sidecar'), '--device', 'cuda', '--max-sidecar-bytes', str(MAX_SIDECAR_BYTES)]
    else:
        args = ['src.token_routing', '--mode', 'real', '--data', EXPORT_MOUNT, '--sidecar', AUXILIARY_MOUNT,
                '--config', str(code / 'matrix.json'), '--trial', str(TRIAL), '--output', str(root / 'trial'), '--device', 'cuda']
    remaining = WATCHDOG_SECONDS - (time.monotonic() - started)
    if remaining <= 0:
        raise TimeoutError('watchdog expired during setup')
    env = dict(os.environ, PYTHONPATH=str(code), PYTHONDONTWRITEBYTECODE='1', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', OMP_NUM_THREADS='2')
    with (root / 'workflow.log').open('a') as log:
        proc = subprocess.Popen([sys.executable, '-m', *args], cwd=code, env=env,
                                stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            status = proc.wait(timeout=remaining)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL); proc.wait()
            raise TimeoutError('workflow watchdog expired')
    if status:
        raise RuntimeError('workflow process failed; inspect workflow.log')
except BaseException:
    (root / 'notebook-traceback.txt').write_text(traceback.format_exc())
    raise
finally:
    archive = shutil.make_archive(str(root), 'zip', root_dir=root.parent, base_dir=root.name)
    print('Preserved output:', archive, flush=True)
'''
    notebook = {'cells': [build_mapper_kaggle.cell('markdown', overview, 'overview'),
                          build_mapper_kaggle.cell('code', setup, 'inputs'),
                          build_mapper_kaggle.cell('code', runner, 'run')],
                'metadata': {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
                             'language_info': {'name': 'python'}}, 'nbformat': 4, 'nbformat_minor': 5}
    name = 'token_' + kind + '.ipynb'
    meta = {'id': f'{owner}/token-{kind}-{run_tag}', 'title': f'Token {kind} {run_tag}', 'code_file': name,
            'language': 'python', 'kernel_type': 'notebook', 'is_private': True, 'enable_gpu': True,
            'enable_internet': False, 'dataset_sources': list(dict.fromkeys([export_source, auxiliary_source])),
            'competition_sources': [], 'kernel_sources': [], 'model_sources': []}
    dest = Path(destination)
    dest.mkdir(parents=True, exist_ok=False)
    (dest / name).write_text(json.dumps(notebook, indent=1) + '\n')
    (dest / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2) + '\n')
    return {name: item['sha256'] for name, item in files.items()}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--kind', required=True, choices=('sidecar', 'trial'))
    p.add_argument('--destination', required=True)
    p.add_argument('--owner', required=True)
    p.add_argument('--run-tag', required=True)
    p.add_argument('--export-source', required=True, help='Kaggle dataset owner/slug for export')
    p.add_argument('--export-mount', required=True, help='exact export path under /kaggle/input')
    p.add_argument('--auxiliary-source', required=True, help='Kaggle dataset owner/slug for model snapshot or sidecar')
    p.add_argument('--auxiliary-mount', required=True, help='exact snapshot or sidecar path under /kaggle/input')
    p.add_argument('--matrix-path')
    p.add_argument('--trial', type=int, choices=(0, 1, 2))
    p.add_argument('--watchdog-seconds', type=int, default=1800)
    p.add_argument('--max-sidecar-bytes', type=int, default=1073741824)
    args = p.parse_args()
    print(json.dumps(build(**vars(args)), indent=2))


if __name__ == '__main__':
    main()
