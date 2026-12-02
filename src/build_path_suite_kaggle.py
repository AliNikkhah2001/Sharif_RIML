"""Build one self-contained Kaggle notebook that runs an entire path trial suite.

Train → latent eval (in trainer) → checkpoints → plots → suite_report.json in one kernel.
Does not submit. Prefer one notebook per path, not one kernel per trial.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODULES = (
    'research_kaggle_runtime.py', 'research_checkpoint.py', 'mapper_sweep.py', 'mapper_training.py',
    'production_mappers.py', 'mapper_sampling.py', 'teacher_dataset.py', 't2i_prompt_manifest.py',
    't2i_approved_bounded.py', 'real_teacher_dataset.py', 'reno_teacher.py', 'sequential_reward_grad.py',
    'export_teacher_mapper.py', 'token_routing.py', 'token_sidecar_runner.py', 'path2_experiment.py',
    'path3_refinement.py', 'path4_geometry.py', 'path5_mixture.py', 'path5_experiment.py',
    'path5_compare.py', 'path_suite_runner.py',
)
CONFIGS = (
    'path1_semantic_routing.json', 'path2_sweep.json', 'path3_sweep.json',
    'path4_geometry.json', 'path5_sweep.json',
)


def cell(kind, source, name):
    value = {'cell_type': kind, 'id': name, 'metadata': {}, 'source': source.splitlines(keepends=True)}
    if kind == 'code':
        value.update(execution_count=None, outputs=[])
    return value


def build(destination, *, path, owner, tag, device='cuda', mode='real',
          export_mount='/kaggle/input/datasets/OWNER/mapper-real-export-v1',
          sidecar_mount='/kaggle/input/SIDECAR', trials='',
          dataset_sources=(), watchdog_seconds=28800):
    if path not in range(1, 6) or device not in ('cpu', 'cuda') or mode not in ('real', 'synthetic'):
        raise ValueError('invalid path/device/mode')
    if not re.fullmatch(r'[a-zA-Z0-9_-]+', owner) or not re.fullmatch(r'[a-z0-9-]{1,24}', tag):
        raise ValueError('invalid owner/tag')
    if type(watchdog_seconds) is not int or not 600 <= watchdog_seconds <= 86400:
        raise ValueError('watchdog_seconds out of range')
    for source in dataset_sources:
        if not re.fullmatch(r'[a-zA-Z0-9_-]+/[a-zA-Z0-9_-]+', source):
            raise ValueError('dataset sources must be owner/slug')
    mount = Path(export_mount)
    if not mount.is_absolute() or not mount.is_relative_to('/kaggle/input') or '..' in mount.parts:
        raise ValueError('export_mount must be under /kaggle/input')
    try:
        revision = subprocess.run(
            ['git', 'rev-parse', 'HEAD'], cwd=ROOT, capture_output=True, text=True, check=True,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        revision = 'unknown'

    files = {f'src/{name}': (ROOT / 'src' / name).read_bytes() for name in MODULES}
    files.update({f'configs/{name}': (ROOT / 'configs' / name).read_bytes() for name in CONFIGS})
    embedded = {
        name: {'data': base64.b64encode(raw).decode(), 'sha256': hashlib.sha256(raw).hexdigest()}
        for name, raw in files.items()
    }
    settings = dict(
        path=path, mode=mode, device=device, export_mount=export_mount,
        sidecar_mount=sidecar_mount, trials=trials, watchdog_seconds=watchdog_seconds,
        revision=revision, tag=tag,
    )
    overview = f'''# Path {path} full suite (self-contained)

One notebook = all configured trials for this path on the mounted export.
Each trial writes checkpoints + metrics; the suite writes plots and `suite_report.json`.
Skip trials already complete under the working output when re-run.
Path 3 trial 0 is omitted in real mode (synthetic-only guard).
Latent validation MSE is recorded from trainers — not CompBench/Main Results.
Internet off. Download the working tree when the kernel finishes.
'''
    setup = 'FILES = ' + repr(embedded) + '\nSETTINGS = ' + repr(settings) + '\n'
    runner = r'''import base64, hashlib, json, os, subprocess, sys
from pathlib import Path
work = Path('/kaggle/working')
work.mkdir(parents=True, exist_ok=True)
code = work / ('path-suite-code-' + str(SETTINGS['path']))
if code.exists():
    import shutil
    shutil.rmtree(code)
code.mkdir()
for name, entry in FILES.items():
    raw = base64.b64decode(entry['data'], validate=True)
    if hashlib.sha256(raw).hexdigest() != entry['sha256']:
        raise ValueError('embedded source hash mismatch: ' + name)
    dest = code / name
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(raw)
(code / 'src' / '__init__.py').write_text('')
out = work / ('path-suite-' + str(SETTINGS['path']) + '-' + SETTINGS['tag'])
out.mkdir(exist_ok=True)
# Resolve export mount: prefer configured path, else datasets/<owner>/slug layout.
export = Path(SETTINGS['export_mount'])
if not (export / 'manifest.json').exists():
    candidates = list(Path('/kaggle/input').glob('**/mapper-real-export-v1'))
    candidates += list(Path('/kaggle/input').glob('**/datasets/**/mapper-real-export-v1'))
    for c in candidates:
        if (c / 'manifest.json').exists():
            export = c
            break
    else:
        # unzip nested export if present
        for c in Path('/kaggle/input').rglob('manifest.json'):
            if 'mapper' in str(c).lower() or 'export' in str(c).lower():
                export = c.parent
                break
SETTINGS = dict(SETTINGS)
SETTINGS['export_mount'] = str(export)
(code / 'resolved-settings.json').write_text(json.dumps(SETTINGS, indent=2) + '\n')
env = dict(os.environ, PYTHONPATH=str(code), PYTHONDONTWRITEBYTECODE='1', PYTHONUNBUFFERED='1',
           CUBLAS_WORKSPACE_CONFIG=':4096:8', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
cmd = [sys.executable, '-m', 'src.path_suite_runner',
       '--code', str(code), '--output', str(out),
       '--path', str(SETTINGS['path']),
       '--export-mount', SETTINGS['export_mount'],
       '--device', SETTINGS['device'], '--mode', SETTINGS['mode'],
       '--sidecar-mount', SETTINGS['sidecar_mount'],
       '--watchdog-seconds', str(SETTINGS['watchdog_seconds'])]
if SETTINGS.get('trials'):
    cmd += ['--trials', SETTINGS['trials']]
print('resolved export', export, flush=True)
subprocess.run(cmd, cwd=str(code), env=env, check=True)
print((out / 'suite_report.json').read_text()[:2000])
'''
    nb = {
        'cells': [
            cell('markdown', overview, 'overview'),
            cell('code', setup, 'settings'),
            cell('code', runner, 'run'),
        ],
        'metadata': {
            'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
            'language_info': {'name': 'python'},
        },
        'nbformat': 4,
        'nbformat_minor': 5,
    }
    name = f'path{path}_suite.ipynb'
    meta = {
        'id': f'{owner}/research-path{path}-suite-{tag}',
        'title': f'Research path{path} suite {tag}',
        'code_file': name,
        'language': 'python',
        'kernel_type': 'notebook',
        'is_private': True,
        'enable_gpu': device == 'cuda',
        'enable_internet': False,
        'dataset_sources': list(dict.fromkeys(dataset_sources)),
        'competition_sources': [],
        'kernel_sources': [],
        'model_sources': [],
    }
    dest = Path(destination)
    dest.mkdir(parents=True, exist_ok=True)
    if any(dest.iterdir()):
        raise FileExistsError(f'destination is not empty: {dest}')
    (dest / name).write_text(json.dumps(nb, indent=1) + '\n')
    (dest / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2) + '\n')
    return {name: entry['sha256'] for name, entry in embedded.items()}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--destination', required=True)
    p.add_argument('--path', type=int, required=True, choices=range(1, 6))
    p.add_argument('--owner', required=True)
    p.add_argument('--tag', required=True)
    p.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    p.add_argument('--mode', choices=('real', 'synthetic'), default='real')
    p.add_argument('--export-mount', required=True)
    p.add_argument('--sidecar-mount', default='/kaggle/input/SIDECAR')
    p.add_argument('--trials', default='', help='comma list; empty = all')
    p.add_argument('--dataset-source', action='append', default=[])
    p.add_argument('--watchdog-seconds', type=int, default=28800)
    args = p.parse_args()
    build(
        args.destination, path=args.path, owner=args.owner, tag=args.tag,
        device=args.device, mode=args.mode, export_mount=args.export_mount,
        sidecar_mount=args.sidecar_mount, trials=args.trials,
        dataset_sources=args.dataset_source, watchdog_seconds=args.watchdog_seconds,
    )
    print('built', args.destination)


if __name__ == '__main__':
    main()
