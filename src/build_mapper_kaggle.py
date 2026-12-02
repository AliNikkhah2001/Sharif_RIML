"""Build an unsubmitted one-trial Kaggle mapper notebook; no network action.

Attach a complete verified teacher dataset, then explicitly configure the mount.
The notebook exports train/validation records, trains one original M1/M2/M3
candidate, and runs validation inference variants. No test records are opened.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
from pathlib import Path
import re

from .mapper_sweep import read_json, trial_spec

ROOT = Path(__file__).resolve().parents[1]
MODULES = ('__init__.py', 'export_teacher_mapper.py', 'real_teacher_dataset.py', 'teacher_dataset.py',
           't2i_prompt_manifest.py', 't2i_approved_bounded.py', 'reno_teacher.py', 'sequential_reward_grad.py',
           'mapper_sweep.py', 'mapper_training.py', 'production_mappers.py',
           'mapper_sampling.py', 'mapper_inference_sweep.py', 'token_routing.py')


def cell(kind, source, identity):
    obj = {'cell_type': kind, 'id': identity, 'metadata': {}, 'source': source.splitlines(keepends=True)}
    if kind == 'code':
        obj.update(execution_count=None, outputs=[])
    return obj


def build(destination, config, trial, *, owner, run_tag, dataset_source, teacher_mount, watchdog_seconds=3600,
          resume_source=None, resume_mount=None, wheel_source=None, wheel_mount=None,
          device='cuda', tensorboard='auto', wheel_dir=None):
    if not re.fullmatch(r'[a-zA-Z0-9_-]+', owner) or not re.fullmatch(r'[a-z0-9-]{1,30}', run_tag):
        raise ValueError('invalid owner or run tag')
    if not re.fullmatch(r'[a-zA-Z0-9_-]+/[a-zA-Z0-9_-]+', dataset_source):
        raise ValueError('dataset source must be owner/slug')
    mount = Path(teacher_mount)
    if not mount.is_absolute() or not mount.is_relative_to('/kaggle/input') or '..' in mount.parts or mount == Path('/kaggle/input'):
        raise ValueError('teacher mount must be an absolute dataset path under /kaggle/input')
    if type(watchdog_seconds) is not int or watchdog_seconds < 1:
        raise ValueError('watchdog must be a positive integer')
    for source, path in ((resume_source, resume_mount), (wheel_source, wheel_mount)):
        if bool(source) != bool(path):
            raise ValueError('source and mount must be provided together')
        if source and (not re.fullmatch(r'[a-zA-Z0-9_-]+/[a-zA-Z0-9_-]+', source) or
                       not Path(path).is_absolute() or not Path(path).is_relative_to('/kaggle/input') or
                       '..' in Path(path).parts or Path(path) == Path('/kaggle/input')):
            raise ValueError('invalid attached dataset source or mount')
    if device not in ('cpu', 'cuda') or tensorboard not in ('auto', 'required', 'off'):
        raise ValueError('invalid device or tensorboard mode')
    if wheel_dir and wheel_source:
        raise ValueError('use embedded wheels or a mounted wheel dataset, not both')
    matrix = read_json(config)
    trial_spec(matrix, trial)
    inputs = {'src/' + name: (ROOT / 'src' / name).read_bytes() for name in MODULES}
    inputs['matrix.json'] = Path(config).read_bytes()
    if wheel_dir:
        wheels = list(Path(wheel_dir).glob('*.whl'))
        if not wheels:
            raise ValueError('embedded wheel directory contains no wheels')
        for wheel in wheels:
            inputs['wheels/' + wheel.name] = wheel.read_bytes()
    files = {name: {'data': base64.b64encode(raw).decode(), 'sha256': hashlib.sha256(raw).hexdigest()}
             for name, raw in inputs.items()}
    intro = '''# Original mapper trial and validation inference — unsubmitted

Requires a complete teacher dataset mount, independently reviewed split and
verified provenance. Export and training open train/validation records only;
this notebook does not certify semantic isolation, authenticity or test custody.
Trial configuration is a candidate, not an approved protocol or result. The
notebook executes one selected trial and validation-only inference; checkpoint
selection across trials, held-out test and official image evaluation are separate.
Synthetic checks are not research results. The watchdog covers subprocesses,
not provider hard termination; retained outputs and compute quota are not assured.
Resume only from a trusted prior output mounted under /kaggle/input. A fresh run
tag prevents overwrite. Exact resume requires the same data, code and runtime;
per-session caps reset on resume. Optional embedded or mounted offline wheels can
supply missing dependencies; otherwise the provider image must have them. No network install.
Outputs contain prompt text and training data; handle according to your policy.
'''
    setup = ('FILES = ' + repr(files) + '\nTEACHER_MOUNT = ' + repr(str(mount)) + '\nTRIAL = ' + repr(trial)
             + '\nRUN_TAG = ' + repr(run_tag) + '\nWATCHDOG_SECONDS = ' + repr(watchdog_seconds)
             + '\nRESUME_MOUNT = ' + repr(resume_mount) + '\nWHEEL_MOUNT = ' + repr(wheel_mount)
             + '\nDEVICE = ' + repr(device) + '\nTENSORBOARD = ' + repr(tensorboard)
             + '\nEMBEDDED_WHEELS = ' + repr(bool(wheel_dir)) + '\n')
    runner = r'''import base64, hashlib, json, os, shutil, signal, subprocess, sys, threading, time, traceback
from pathlib import Path
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
root = Path('/kaggle/working') / ('mapper-' + RUN_TAG)
if root.with_suffix('.zip').exists():
    raise FileExistsError('output archive already exists; choose a new run tag')
root.mkdir(exist_ok=False)
code = root / 'code'; code.mkdir()
start = time.monotonic()
def execute(arguments):
    remaining = WATCHDOG_SECONDS - (time.monotonic() - start)
    if remaining <= 0:
        raise TimeoutError('notebook watchdog expired')
    env = dict(os.environ, PYTHONPATH=str(code), PYTHONDONTWRITEBYTECODE='1', PYTHONUNBUFFERED='1')
    with (root / 'workflow.log').open('a', buffering=1) as log:
        proc = subprocess.Popen([sys.executable, '-u', '-m', *arguments], cwd=code, env=env,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, start_new_session=True)
        def forward():
            for line in proc.stdout:
                print(line, end='', flush=True); log.write(line); log.flush()
        reader = threading.Thread(target=forward, daemon=True); reader.start()
        try:
            status = proc.wait(timeout=remaining)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGTERM)
            try: proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL); proc.wait()
            reader.join(timeout=5)
            raise TimeoutError('notebook watchdog expired; cooperative stop requested')
        reader.join(timeout=5)
        if status:
            raise RuntimeError('workflow process failed: ' + arguments[0])
try:
    for name, item in FILES.items():
        raw = base64.b64decode(item['data'], validate=True)
        if hashlib.sha256(raw).hexdigest() != item['sha256']:
            raise ValueError('embedded hash mismatch: ' + name)
        path = code / name; path.parent.mkdir(parents=True, exist_ok=True); path.write_bytes(raw)
    wheels = str(code / 'wheels') if EMBEDDED_WHEELS else WHEEL_MOUNT
    if wheels:
        # Offline, timeout-controlled installation. Provider torch/CUDA is not replaced.
        packages = ['safetensors>=0.4,<1', 'numpy>=2,<3', 'pillow>=10,<13', 'matplotlib>=3.9,<4', 'tqdm>=4,<5']
        if TENSORBOARD == 'required': packages.append('tensorboard>=2.16,<3')
        execute(['pip', 'install', '--no-index', '--find-links', wheels, *packages])
    import torch, safetensors
    from importlib import metadata as md
    versions = {}
    for name in ('torch', 'numpy', 'safetensors', 'pillow', 'matplotlib', 'tqdm', 'tensorboard'):
        try: versions[name] = md.version(name)
        except md.PackageNotFoundError: versions[name] = None
    (root / 'dependency-versions.json').write_text(json.dumps(versions, indent=2) + '\n')
    if DEVICE == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable; no trial started')
    execute(['src.export_teacher_mapper', '--dataset', TEACHER_MOUNT, '--output', str(root / 'export')])
    command = ['src.mapper_sweep', '--mode', 'real', '--data', str(root / 'export'), '--config', str(code / 'matrix.json'),
               '--trial', str(TRIAL), '--output', str(root / 'trial'), '--device', DEVICE, '--tensorboard', TENSORBOARD, '--progress']
    if RESUME_MOUNT: command += ['--resume-from', RESUME_MOUNT]
    execute(command)
    status = json.loads((root / 'trial' / 'metrics.json').read_text())['status']
    if status == 'complete':
        execute(['src.mapper_inference_sweep', '--mode', 'real', '--data', str(root / 'export'), '--run', str(root / 'trial'),
                 '--output', str(root / 'validation-inference.json'), '--device', DEVICE])
    else: print('Training stopped safely:', status, flush=True)
except BaseException:
    (root / 'notebook-traceback.txt').write_text(traceback.format_exc())
    raise
finally:
    # Inventory excludes itself; paths and hashes are relative to the run root.
    entries = []
    for path in sorted(root.rglob('*')):
        if path.is_file() and path.name != 'inventory.json':
            h = hashlib.sha256()
            with path.open('rb') as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b''): h.update(chunk)
            entries.append({'path': str(path.relative_to(root)), 'bytes': path.stat().st_size, 'sha256': h.hexdigest()})
    (root / 'inventory.json').write_text(json.dumps({'schema': 'mapper-output-inventory-v1', 'files': entries}, indent=2) + '\n')
    archive = shutil.make_archive(str(root), 'zip', root_dir=root.parent, base_dir=root.name)
    print('Kaggle output directory:', root, '\nOutput archive:', archive, flush=True)
    print('Hard provider termination may prevent output persistence or archive creation.', flush=True)
'''
    notebook = {'cells': [cell('markdown', intro, 'overview'), cell('code', setup, 'inputs'), cell('code', runner, 'run')],
                'metadata': {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
                             'language_info': {'name': 'python'}}, 'nbformat': 4, 'nbformat_minor': 5}
    meta = {'id': f'{owner}/mapper-{run_tag}', 'title': f'Mapper validation {run_tag}', 'code_file': 'mapper.ipynb',
            'language': 'python', 'kernel_type': 'notebook', 'is_private': True, 'enable_gpu': device == 'cuda',
            'enable_internet': False, 'dataset_sources': list(dict.fromkeys(x for x in (dataset_source, resume_source, wheel_source) if x)), 'competition_sources': [],
            'kernel_sources': [], 'model_sources': []}
    dest = Path(destination)
    dest.mkdir(parents=True, exist_ok=False)
    (dest / 'mapper.ipynb').write_text(json.dumps(notebook, indent=1) + '\n')
    (dest / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2) + '\n')
    return {name: item['sha256'] for name, item in files.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--destination', required=True)
    parser.add_argument('--config', required=True)
    parser.add_argument('--trial', type=int, required=True)
    parser.add_argument('--owner', required=True)
    parser.add_argument('--run-tag', required=True)
    parser.add_argument('--dataset-source', required=True)
    parser.add_argument('--teacher-mount', required=True)
    parser.add_argument('--watchdog-seconds', type=int, default=3600)
    parser.add_argument('--resume-source', help='owner/slug of trusted previous output dataset')
    parser.add_argument('--resume-mount', help='mounted previous trial directory under /kaggle/input')
    parser.add_argument('--wheel-dir', help='embed local wheelhouse (including transitive dependencies)')
    parser.add_argument('--wheel-source', help='owner/slug of offline wheel dataset')
    parser.add_argument('--wheel-mount', help='mounted wheel directory under /kaggle/input')
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    parser.add_argument('--tensorboard', choices=('auto', 'required', 'off'), default='auto')
    args = parser.parse_args()
    print(json.dumps(build(args.destination, args.config, args.trial, owner=args.owner, run_tag=args.run_tag,
                           dataset_source=args.dataset_source, teacher_mount=args.teacher_mount,
                           watchdog_seconds=args.watchdog_seconds, resume_source=args.resume_source,
                           resume_mount=args.resume_mount, wheel_source=args.wheel_source, wheel_mount=args.wheel_mount,
                           device=args.device, tensorboard=args.tensorboard, wheel_dir=args.wheel_dir), indent=2))


if __name__ == '__main__':
    main()
