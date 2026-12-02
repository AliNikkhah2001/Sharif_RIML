"""Build self-contained, unsubmitted notebooks for research paths 1–5."""
from __future__ import annotations
import argparse
import base64
import hashlib
import json
from pathlib import Path
import re
import subprocess

ROOT = Path(__file__).resolve().parents[1]
MODULES = ('research_kaggle_runtime.py', 'research_checkpoint.py', 'mapper_sweep.py', 'mapper_training.py', 'production_mappers.py',
           'mapper_sampling.py', 'teacher_dataset.py', 't2i_prompt_manifest.py', 't2i_approved_bounded.py',
           'real_teacher_dataset.py', 'reno_teacher.py', 'sequential_reward_grad.py', 'export_teacher_mapper.py',
           'token_routing.py', 'token_sidecar_runner.py', 'path2_experiment.py', 'path3_refinement.py',
           'path4_geometry.py', 'path5_mixture.py', 'path5_experiment.py', 'path5_compare.py')
CONFIGS = ('path1_semantic_routing.json', 'path2_sweep.json', 'path3_sweep.json', 'path4_geometry.json', 'path5_sweep.json')


def cell(kind, source, name):
    value = {'cell_type': kind, 'id': name, 'metadata': {}, 'source': source.splitlines(keepends=True)}
    if kind == 'code': value.update(execution_count=None, outputs=[])
    return value


def build(destination, *, path, owner, tag, mode='synthetic', device='cpu', action='trial', trial=0,
          export_mount='/kaggle/input/EXPORT', sidecar_mount='/kaggle/input/SIDECAR',
          teacher_mount='/kaggle/input/TEACHER', snapshot_mount='/kaggle/input/SNAPSHOT',
          resume_mount='', dataset_sources=(), kernel_sources=(), watchdog_seconds=3600):
    if path not in range(1, 6) or mode not in ('real', 'synthetic') or device not in ('cpu', 'cuda'):
        raise ValueError('invalid path, mode or device')
    if action not in ('trial', 'export', 'sidecar') or (action == 'sidecar' and path != 1): raise ValueError('invalid action')
    if mode == 'synthetic' and (device != 'cpu' or action != 'trial'): raise ValueError('synthetic requires CPU trial')
    if type(trial) is not int or trial < 0 or type(watchdog_seconds) is not int or not 1 <= watchdog_seconds <= 86400: raise ValueError('invalid trial or watchdog')
    if not re.fullmatch(r'[a-zA-Z0-9_-]+', owner) or not re.fullmatch(r'[a-z0-9-]{1,20}', tag): raise ValueError('invalid owner/tag')
    for source in (*dataset_sources, *kernel_sources):
        if not re.fullmatch(r'[a-zA-Z0-9_-]+/[a-zA-Z0-9_-]+', source): raise ValueError('sources must be owner/slug')
    for mount in (export_mount, sidecar_mount, teacher_mount, snapshot_mount, resume_mount):
        if mount and (not Path(mount).is_absolute() or not Path(mount).is_relative_to('/kaggle/input') or '..' in Path(mount).parts or Path(mount) == Path('/kaggle/input')):
            raise ValueError('mount must be below /kaggle/input')
    if resume_mount:
        if action != 'trial': raise ValueError('resume supports trials only')
        if path == 1: raise ValueError('resume is not supported for Path 1')
    try: revision = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.SubprocessError): revision = 'unknown'
    files = {f'src/{name}': (ROOT / 'src' / name).read_bytes() for name in MODULES}
    files.update({f'configs/{name}': (ROOT / 'configs' / name).read_bytes() for name in CONFIGS})
    embedded = {name: {'data': base64.b64encode(raw).decode(), 'sha256': hashlib.sha256(raw).hexdigest()} for name, raw in files.items()}
    settings = dict(path=path, action=action, mode=mode, device=device, trial=trial, export_mount=export_mount,
                    sidecar_mount=sidecar_mount, teacher_mount=teacher_mount, snapshot_mount=snapshot_mount,
                    resume_mount=resume_mount, watchdog_seconds=watchdog_seconds, revision=revision)
    overview = '''# Offline research path notebook

One trial or preparation action per run; source and configs are embedded and checked.
Synthetic CPU runs use a deliberately tiny, separately saved configuration: software checks only, not research results.
Real trials retain the embedded candidate configuration. Review approval, splits, resource gates and evaluator limitations before running.
Path 1 needs an aligned token sidecar; use the sidecar action with the exact offline snapshot. All paths need a complete verified train/validation export; the export action converts completed teacher records, not generate them.
Paths 2, 3 and 5 accept trusted latest checkpoints for resume; Path 4 accepts a trusted prior trial directory for resume under its own identity checks. Training progress is recorded in metrics.json.
The subprocess watchdog is not a provider hard stop; initialization and Path 1 input loading may precede it, and forced termination may prevent export. Output retention is not guaranteed. Download/publish outputs separately.
'''
    setup = 'FILES = ' + repr(embedded) + '\nSETTINGS = ' + repr(settings) + '\n'
    runner = r'''import base64, hashlib, json, os, subprocess, sys
from pathlib import Path
work = Path('/kaggle/working')
work.mkdir(parents=True, exist_ok=True)
code = work / ('research-code-' + str(SETTINGS['path']) + '-' + str(SETTINGS['trial']))
code.mkdir(exist_ok=False)
for name, entry in FILES.items():
    raw = base64.b64decode(entry['data'], validate=True)
    if hashlib.sha256(raw).hexdigest() != entry['sha256']:
        raise ValueError('embedded source hash mismatch: ' + name)
    dest = code / name
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(raw)
(code / 'src' / '__init__.py').write_text('')
settings_file = code / 'settings.json'
settings_file.write_text(json.dumps(SETTINGS, sort_keys=True, indent=2) + '\n')
output = work / ('research-path-' + str(SETTINGS['path']) + '-' + SETTINGS['action'] + '-' + str(SETTINGS['trial']))
env = dict(os.environ, PYTHONPATH=str(code), PYTHONDONTWRITEBYTECODE='1', CUBLAS_WORKSPACE_CONFIG=':4096:8')
subprocess.run([sys.executable, '-m', 'src.research_kaggle_runtime', '--settings', str(settings_file), '--code', str(code), '--output', str(output)], cwd=code, env=env, check=True)
'''
    nb = {'cells': [cell('markdown', overview, 'overview'), cell('code', setup, 'settings'), cell('code', runner, 'run')],
          'metadata': {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'}, 'language_info': {'name': 'python'}}, 'nbformat': 4, 'nbformat_minor': 5}
    name = f'path{path}.ipynb'
    meta = {'id': f'{owner}/research-path{path}-{tag}', 'title': f'Research path{path} {tag}', 'code_file': name,
            'language': 'python', 'kernel_type': 'notebook', 'is_private': True, 'enable_gpu': device == 'cuda', 'enable_internet': False,
            'dataset_sources': list(dict.fromkeys(dataset_sources)), 'competition_sources': [], 'kernel_sources': list(dict.fromkeys(kernel_sources)), 'model_sources': []}
    dest = Path(destination); dest.mkdir(parents=True, exist_ok=True)
    if any(dest.iterdir()): raise FileExistsError(f'destination is not empty: {dest}')
    (dest / name).write_text(json.dumps(nb, indent=1) + '\n')
    (dest / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2) + '\n')
    return {name: entry['sha256'] for name, entry in embedded.items()}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--destination', required=True); p.add_argument('--path', type=int, required=True, choices=range(1, 6))
    p.add_argument('--owner', required=True); p.add_argument('--tag', required=True)
    p.add_argument('--mode', choices=('synthetic', 'real'), default='synthetic'); p.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    p.add_argument('--action', choices=('trial', 'export', 'sidecar'), default='trial'); p.add_argument('--trial', type=int, default=0)
    for name, default in [('export-mount', '/kaggle/input/EXPORT'), ('sidecar-mount', '/kaggle/input/SIDECAR'), ('teacher-mount', '/kaggle/input/TEACHER'), ('snapshot-mount', '/kaggle/input/SNAPSHOT'), ('resume-mount', '')]: p.add_argument('--' + name, default=default)
    p.add_argument('--dataset-source', dest='dataset_sources', action='append', default=[])
    p.add_argument('--kernel-source', dest='kernel_sources', action='append', default=[])
    p.add_argument('--watchdog-seconds', type=int, default=3600)
    print(json.dumps(build(**vars(p.parse_args())), indent=2, sort_keys=True))

if __name__ == '__main__': main()
