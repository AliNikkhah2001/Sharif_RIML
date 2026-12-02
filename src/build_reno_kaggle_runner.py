"""Build an exploratory Kaggle runner embedding the verified code and input plan.

The GPU session downloads pinned inputs itself. No credentials or weights are
embedded. Successful execution is not evidence of teacher equivalence.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
from pathlib import Path
import tempfile

from reno_kaggle_bundle import build_bundle

ROOT = Path(__file__).resolve().parents[1]
STAGING = ROOT / 'data/raw/reno-staging'

def cell(kind, text, ident):
    item = {'cell_type': kind, 'id': ident, 'metadata': {}, 'source': text.splitlines(keepends=True)}
    if kind == 'code':
        item.update(execution_count=None, outputs=[])
    return item


def build(mode='joint'):
    if mode not in ('joint', 'sequential'):
        raise ValueError('mode must be joint or sequential')
    dest = ROOT / f'notebooks/kaggle_reno_{mode}'
    plan = json.loads((STAGING / 'provenance.json').read_text())
    with tempfile.TemporaryDirectory() as tmp:
        code = Path(tmp) / 'code.zip'
        build_bundle(ROOT, code)
        code_bytes = code.read_bytes()
    code_sha = hashlib.sha256(code_bytes).hexdigest()
    stage_bytes = (ROOT / 'src/stage_reno_inputs.py').read_bytes()
    stage_sha = hashlib.sha256(stage_bytes).hexdigest()
    embedded = 'CODE_B64 = ' + repr(base64.b64encode(code_bytes).decode()) + '\n'
    embedded += 'CODE_SHA256 = ' + repr(code_sha) + '\n'
    embedded += 'STAGER_B64 = ' + repr(base64.b64encode(stage_bytes).decode()) + '\n'
    embedded += 'STAGER_SHA256 = ' + repr(stage_sha) + '\n'
    embedded += 'PLAN = ' + repr(plan) + '\n'
    embedded += 'DIAGNOSTIC_MODE = ' + repr(mode) + '\n'
    overview = f'''# ReNO four-reward {mode} diagnostic

One exploratory synthetic prompt and one gradient point, not teacher dataset generation.
The pinned inputs (~18.2 GB) are downloaded in this GPU session; dependency resolution,
actual reward models, gradient computation and original ReNO numerical equivalence are
unverified until observed. SHA-256 and Git metadata checks enforce consistency, not
security. Restricted PyTorch loading is used, not a sandbox. Output records hardware,
logs, results or failure and is archived. User has authorized up to 48 GPU-hours;
operator monitors a 60-minute Kaggle session timeout (nominal up to 2 GPU-hours
if two GPUs are allocated). Device capacity above 14 GiB is an assignment deviation.
'''
    run = r'''import base64, hashlib, json, os, shutil, subprocess, sys, tempfile, traceback, zipfile
from pathlib import Path
root = Path('/kaggle/working/reno-joint-run')
root.mkdir(exist_ok=False)
staging = Path(tempfile.mkdtemp(prefix='reno-inputs-'))
try:
    gpu = subprocess.run(['nvidia-smi', '--query-gpu=uuid,name,memory.total,memory.used,driver_version', '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=10)
    (root / 'nvidia-smi.txt').write_text(gpu.stdout + gpu.stderr)
    code = base64.b64decode(CODE_B64, validate=True)
    stage = base64.b64decode(STAGER_B64, validate=True)
    if hashlib.sha256(code).hexdigest() != CODE_SHA256 or hashlib.sha256(stage).hexdigest() != STAGER_SHA256:
        raise ValueError('embedded code digest mismatch')
    code_dir = root / 'code'; code_dir.mkdir()
    archive = root / 'code.zip'; archive.write_bytes(code)
    with zipfile.ZipFile(archive) as z:
        z.extractall(code_dir)
    (code_dir / 'src' / 'stage_reno_inputs.py').write_bytes(stage)
    sys.path.insert(0, str(code_dir / 'src'))
    import stage_reno_inputs as stager
    from reno_kaggle_bundle import prepare, verify_bundle
    verify_bundle(code_dir)
    stager.stage(staging, PLAN)
    stager.create_manifest(staging, PLAN)
    manifest = prepare(staging, root / 'setup', install=True)
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['TRANSFORMERS_OFFLINE'] = '1'
    os.environ['USE_TF'] = '0'
    os.environ['USE_FLAX'] = '0'
    from reno_kaggle_diagnostic import run
    run(manifest, root / 'diagnostic', DIAGNOSTIC_MODE)
except BaseException:
    (root / 'notebook-traceback.txt').write_text(traceback.format_exc())
    raise
finally:
    shutil.rmtree(staging, ignore_errors=True)
    output = shutil.make_archive(str(root), 'zip', root_dir=root.parent, base_dir=root.name)
    print('Preserved output:', output)
'''
    notebook = {'cells': [cell('markdown', overview, 'overview'), cell('code', embedded, 'embedded'), cell('code', run, 'run')],
                'metadata': {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'}, 'language_info': {'name': 'python'}},
                'nbformat': 4, 'nbformat_minor': 5}
    metadata = {'id': f'alinikkhah2001/reno-{mode}-gpu-diagnostic', 'title': f'ReNO {mode.title()} GPU Diagnostic',
                'code_file': f'reno_{mode}.ipynb', 'language': 'python', 'kernel_type': 'notebook',
                'is_private': True, 'enable_gpu': True, 'enable_internet': True,
                'dataset_sources': [], 'competition_sources': [], 'kernel_sources': [], 'model_sources': []}
    dest.mkdir(parents=True, exist_ok=True)
    (dest / f'reno_{mode}.ipynb').write_text(json.dumps(notebook, indent=1) + '\n')
    (dest / 'kernel-metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
    print(json.dumps({'code_sha256': code_sha, 'stager_sha256': stage_sha, 'files': len(plan['files']), 'bytes': plan['total_bytes']}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=('joint', 'sequential'), default='joint')
    build(parser.parse_args().mode)
