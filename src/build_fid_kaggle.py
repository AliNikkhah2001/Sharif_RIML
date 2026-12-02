"""Stage a self-contained, unsubmitted Kaggle FID notebook; no remote actions."""
import argparse
import base64
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def cell(kind, text, name):
    result = {'cell_type': kind, 'id': name, 'metadata': {}, 'source': text.splitlines(keepends=True)}
    if kind == 'code':
        result.update(execution_count=None, outputs=[])
    return result


def build(destination):
    code = (ROOT / 'src' / 'fid_runner.py').read_bytes()
    encoded = base64.b64encode(code).decode()
    digest = hashlib.sha256(code).hexdigest()
    intro = '''# FID on supplied images — unsubmitted template

Attach independently verified real and generated image directories, the upstream
weights, and a provenance JSON. Nothing is downloaded or run during staging.
Change paths and counts below, select a suitable CUDA torch/torchvision pair,
and install pytorch-fid==0.3.0 and compatible numpy/scipy/Pillow as needed.
Record exact versions and ensure CUBLAS_WORKSPACE_CONFIG is set before importing
torch. The run is exploratory and 180 samples are insufficient. Methods must
use the same count and independently verified prompt/seed keys. No data or
license/reference choice is asserted by this notebook. See src/fid_workflow.txt.
Logs, state and output are retained in a fresh run directory. There is no resume;
provider hard kills can lose local files and prevent final inventory creation.
A provider-level timeout and independent quota monitoring remain necessary.
'''
    setup = f'''import os, base64, hashlib
from pathlib import Path
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
code = base64.b64decode({encoded!r}, validate=True)
if hashlib.sha256(code).hexdigest() != {digest!r}:
    raise ValueError('embedded runner hash mismatch')
'''
    run = '''import importlib.metadata, json, subprocess, sys, time, traceback
# Replace all placeholders after attaching data and verifying provenance.
real_dir = '/kaggle/input/REPLACE/real'
generated_dir = '/kaggle/input/REPLACE/generated'
weights = '/kaggle/input/REPLACE/pt_inception-2015-12-05-6726825d.pth'
provenance = '/kaggle/input/REPLACE/provenance.json'
real_count, generated_count, selection_seed = 5000, 5000, 123
device, timeout_seconds = 'cuda', 3600
run_dir = Path('/kaggle/working/fid-run-001')  # fresh, unique name
run_dir.mkdir(parents=True, exist_ok=False)
path = run_dir / 'fid_runner.py'
path.write_bytes(code)
state = {'status': 'started', 'limitation': 'No resume; provider hard kill can lose local files.'}
started = time.monotonic()
def save_state():
    temp = run_dir / 'state.json.tmp'
    temp.write_text(json.dumps(state, indent=2, sort_keys=True) + '\\n')
    os.replace(temp, run_dir / 'state.json')
save_state()
try:
    if any('REPLACE' in value for value in (real_dir, generated_dir, weights, provenance)):
        raise ValueError('Configure and independently verify all inputs before running')
    versions = {name: importlib.metadata.version(name) for name in
                ('pytorch-fid', 'torch', 'torchvision', 'numpy', 'scipy', 'Pillow')}
    if versions['pytorch-fid'] != '0.3.0':
        raise ValueError('pytorch-fid==0.3.0 required')
    state['package_versions'] = versions
    state['status'] = 'running'; save_state()
    output = run_dir / 'fid-result.json'
    command = [sys.executable, '-u', str(path), '--real-dir', real_dir,
               '--generated-dir', generated_dir, '--real-count', str(real_count),
               '--generated-count', str(generated_count), '--seed', str(selection_seed),
               '--weights', weights, '--provenance', provenance, '--output', str(output),
               '--device', device, '--batch-size', '1']
    print('Starting FID; see', run_dir / 'fid.log', flush=True)
    with (run_dir / 'fid.log').open('x') as log:
        subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=timeout_seconds)
    if not output.is_file():
        raise RuntimeError('FID process did not produce the expected result')
    state['status'] = 'completed'
except BaseException as exc:
    state.update(status='failed', error_type=type(exc).__name__, error=str(exc))
    (run_dir / 'traceback.txt').write_text(traceback.format_exc())
    raise
finally:
    state['elapsed_seconds'] = time.monotonic() - started
    save_state()
    inventory = {}
    for item in sorted(run_dir.rglob('*')):
        if item.is_symlink():
            raise ValueError('refusing to inventory symlink')
        if item.is_file() and item.name != 'artifact_inventory.json':
            digest = hashlib.sha256()
            with item.open('rb') as stream:
                for block in iter(lambda: stream.read(1024 * 1024), b''):
                    digest.update(block)
            inventory[item.relative_to(run_dir).as_posix()] = {'sha256': digest.hexdigest(), 'bytes': item.stat().st_size}
    (run_dir / 'artifact_inventory.json').write_text(json.dumps({'files': inventory}, indent=2, sort_keys=True) + '\\n')
    print('Retain and verify:', run_dir, flush=True)
'''
    notebook = {'cells': [cell('markdown', intro, 'intro'), cell('code', setup, 'setup'), cell('code', run, 'run')],
                'metadata': {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
                             'language_info': {'name': 'python'}}, 'nbformat': 4, 'nbformat_minor': 5}
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    output = destination / 'fid.ipynb'
    with output.open('x') as f:
        json.dump(notebook, f, indent=1)
        f.write('\n')
    return digest


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--destination', required=True)
    args = parser.parse_args()
    print('Embedded runner sha256:', build(args.destination))
