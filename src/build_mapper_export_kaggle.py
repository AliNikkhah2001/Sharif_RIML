"""Build an unsubmitted Kaggle notebook that trains one mapper trial on a pre-exported dataset.

Unlike build_mapper_kaggle, this mounts mapper-real-export-v1 (train/validation
safetensors) and does not re-run export_teacher_mapper. Selection across trials,
held-out VQA and test release remain separate.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import re
from pathlib import Path

from .mapper_sweep import read_json, trial_spec

ROOT = Path(__file__).resolve().parents[1]
MODULES = (
    '__init__.py',
    'mapper_sweep.py',
    'mapper_training.py',
    'production_mappers.py',
    'mapper_sampling.py',
    'mapper_inference_sweep.py',
    'teacher_dataset.py',
    't2i_prompt_manifest.py',
    'token_routing.py',
)


def cell(kind, source, identity):
    obj = {'cell_type': kind, 'id': identity, 'metadata': {}, 'source': source.splitlines(keepends=True)}
    if kind == 'code':
        obj.update(execution_count=None, outputs=[])
    return obj


def build(destination, config, trial, *, owner, run_tag, dataset_source, export_mount,
          watchdog_seconds=3600, resume_source=None, resume_mount=None, device='cuda',
          tensorboard='auto'):
    if not re.fullmatch(r'[a-zA-Z0-9_-]+', owner) or not re.fullmatch(r'[a-z0-9-]{1,30}', run_tag):
        raise ValueError('invalid owner or run tag')
    if not re.fullmatch(r'[a-zA-Z0-9_-]+/[a-zA-Z0-9_-]+', dataset_source):
        raise ValueError('dataset source must be owner/slug')
    mount = Path(export_mount)
    if (not mount.is_absolute() or not mount.is_relative_to('/kaggle/input')
            or '..' in mount.parts or mount == Path('/kaggle/input')):
        raise ValueError('export mount must be an absolute dataset path under /kaggle/input')
    if type(watchdog_seconds) is not int or watchdog_seconds < 1:
        raise ValueError('watchdog must be a positive integer')
    if bool(resume_source) != bool(resume_mount):
        raise ValueError('resume source and mount must be provided together')
    if resume_source and (not re.fullmatch(r'[a-zA-Z0-9_-]+/[a-zA-Z0-9_-]+', resume_source)
                          or not Path(resume_mount).is_absolute()
                          or not Path(resume_mount).is_relative_to('/kaggle/input')):
        raise ValueError('invalid resume source or mount')
    if device not in ('cpu', 'cuda') or tensorboard not in ('auto', 'required', 'off'):
        raise ValueError('invalid device or tensorboard mode')
    matrix = read_json(config)
    trial_spec(matrix, trial)
    inputs = {'src/' + name: (ROOT / 'src' / name).read_bytes() for name in MODULES}
    inputs['matrix.json'] = Path(config).read_bytes()
    files = {name: {'data': base64.b64encode(raw).decode(), 'sha256': hashlib.sha256(raw).hexdigest()}
             for name, raw in inputs.items()}
    intro = '''# Mapper trial on pre-exported real pairs — unsubmitted

Mounts an existing mapper-real-export-v1 dataset. Does not open test records.
Checkpoint selection across trials and official VQA are separate. Synthetic
checks are not research results.
'''
    setup = (
        'FILES = ' + repr(files)
        + '\nEXPORT_MOUNT = ' + repr(str(mount))
        + '\nTRIAL = ' + repr(trial)
        + '\nRUN_TAG = ' + repr(run_tag)
        + '\nWATCHDOG_SECONDS = ' + repr(watchdog_seconds)
        + '\nRESUME_MOUNT = ' + repr(resume_mount)
        + '\nDEVICE = ' + repr(device)
        + '\nTENSORBOARD = ' + repr(tensorboard)
        + '\n'
    )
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
    import torch
    if DEVICE == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable; no trial started')
    required = ('manifest.json', 'train.safetensors', 'validation.safetensors')
    def _export_ok(folder):
        return folder.is_dir() and all((folder / name).is_file() for name in required)
    def _list_input(limit=200):
        inp = Path('/kaggle/input')
        if not inp.exists():
            return ['/kaggle/input missing']
        out = []
        for path in sorted(inp.rglob('*')):
            out.append(str(path) + ('/' if path.is_dir() else ''))
            if len(out) >= limit:
                out.append('...truncated...')
                break
        return out
    export = Path(EXPORT_MOUNT)
    if not _export_ok(export):
        # Zip-mode datasets sometimes expose a single archive instead of loose files.
        for archive in list(export.glob('*.zip')) + list(Path('/kaggle/input').glob('*/*.zip')):
            dest = root / 'export-unpacked'
            if dest.exists():
                shutil.rmtree(dest)
            dest.mkdir(parents=True)
            shutil.unpack_archive(str(archive), str(dest))
            if _export_ok(dest):
                export = dest
                break
            nested = [p for p in dest.rglob('manifest.json')]
            for man in nested:
                if _export_ok(man.parent):
                    export = man.parent
                    break
            if _export_ok(export):
                break
    if not _export_ok(export):
        hits = []
        for man in Path('/kaggle/input').rglob('manifest.json'):
            if _export_ok(man.parent):
                hits.append(man.parent)
        if len(hits) == 1:
            export = hits[0]
        else:
            raise FileNotFoundError(
                'missing export files under ' + str(EXPORT_MOUNT)
                + '; resolved=' + str(export)
                + '; hits=' + repr([str(h) for h in hits])
                + '; input_tree=' + repr(_list_input()))
    print('Using export mount:', export, flush=True)
    command = ['src.mapper_sweep', '--mode', 'real', '--data', str(export), '--config', str(code / 'matrix.json'),
               '--trial', str(TRIAL), '--output', str(root / 'trial'), '--device', DEVICE, '--tensorboard', TENSORBOARD, '--progress']
    if RESUME_MOUNT: command += ['--resume-from', RESUME_MOUNT]
    execute(command)
    status = json.loads((root / 'trial' / 'metrics.json').read_text())['status']
    if status == 'complete':
        execute(['src.mapper_inference_sweep', '--mode', 'real', '--data', str(export), '--run', str(root / 'trial'),
                 '--output', str(root / 'validation-inference.json'), '--device', DEVICE])
    else:
        print('Training stopped safely:', status, flush=True)
except BaseException:
    (root / 'notebook-traceback.txt').write_text(traceback.format_exc())
    raise
finally:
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
'''
    notebook = {
        'cells': [cell('markdown', intro, 'overview'), cell('code', setup, 'inputs'), cell('code', runner, 'run')],
        'metadata': {
            'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
            'language_info': {'name': 'python'},
        },
        'nbformat': 4,
        'nbformat_minor': 5,
    }
    # Title slugifies to mapper-export-trial-{run_tag}; keep id aligned with that.
    meta = {
        'id': f'{owner}/mapper-export-trial-{run_tag}',
        'title': f'Mapper export trial {run_tag}',
        'code_file': 'mapper.ipynb',
        'language': 'python',
        'kernel_type': 'notebook',
        'is_private': True,
        'enable_gpu': device == 'cuda',
        'enable_internet': False,
        'dataset_sources': list(dict.fromkeys(x for x in (dataset_source, resume_source) if x)),
        'competition_sources': [],
        'kernel_sources': [],
        'model_sources': [],
    }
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
    parser.add_argument('--export-mount', required=True)
    parser.add_argument('--watchdog-seconds', type=int, default=3600)
    parser.add_argument('--resume-source')
    parser.add_argument('--resume-mount')
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    parser.add_argument('--tensorboard', choices=('auto', 'required', 'off'), default='auto')
    args = parser.parse_args()
    print(json.dumps(build(
        args.destination, args.config, args.trial, owner=args.owner, run_tag=args.run_tag,
        dataset_source=args.dataset_source, export_mount=args.export_mount,
        watchdog_seconds=args.watchdog_seconds, resume_source=args.resume_source,
        resume_mount=args.resume_mount, device=args.device, tensorboard=args.tensorboard), indent=2))


if __name__ == '__main__':
    main()
