"""Build a self-contained Kaggle CPU software preflight for mapper checkpoints.

The notebook exercises synthetic data only; it does not establish GPU or model
quality. It embeds source bytes, saves the full output directory and records the
runtime. Provider hard termination may prevent the final archive from being made.
"""
from __future__ import annotations

import base64
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FILES = ('src/__init__.py', 'src/production_mappers.py', 'src/mapper_training.py',
         'tests/test_production_mappers.py')


def build(destination, owner='alinikkhah2001', tag='preflight1'):
    if not owner.replace('-', '').replace('_', '').isalnum() or not tag.replace('-', '').isalnum():
        raise ValueError('invalid owner or tag')
    data = {name: (ROOT / name).read_bytes() for name in FILES}
    payload = {name: {'bytes': base64.b64encode(raw).decode(), 'sha256': hashlib.sha256(raw).hexdigest()}
               for name, raw in data.items()}
    code = '''import base64, hashlib, json, os, platform, shutil, subprocess, sys, time, traceback
from pathlib import Path
root = Path(os.environ.get('MAPPER_PREFLIGHT_ROOT', '/kaggle/working/mapper-cpu-preflight'))
root.mkdir(parents=True, exist_ok=False)
code = root / 'code'
code.mkdir()
os.environ.update(OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
result = {'scope': 'synthetic CPU plumbing only, not research results', 'status': 'started',
          'python': sys.version, 'platform': platform.platform(), 'started': time.time()}
try:
    for name, entry in FILES.items():
        raw = base64.b64decode(entry['bytes'], validate=True)
        if hashlib.sha256(raw).hexdigest() != entry['sha256']:
            raise ValueError('embedded source hash mismatch: ' + name)
        p = code / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(raw)
    import torch, pytest
    result.update(torch=str(torch.__version__), pytest=pytest.__version__, cuda_available=torch.cuda.is_available())
    env = dict(os.environ, PYTHONPATH=str(code), PYTEST_DISABLE_PLUGIN_AUTOLOAD='1')
    cmd = [sys.executable, '-m', 'pytest', '-v', '-s', str(code / 'tests/test_production_mappers.py')]
    print('Starting synthetic M1/M2/M3 checkpoint and resume validation', flush=True)
    with (root / 'test.log').open('w') as log:
        proc = subprocess.run(cmd, cwd=code, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=600)
    result.update(status='passed' if proc.returncode == 0 else 'failed', returncode=proc.returncode)
    print((root / 'test.log').read_text(), flush=True)
    if proc.returncode:
        raise RuntimeError('synthetic preflight tests failed')
except BaseException as exc:
    result.update(status='failed', error=repr(exc))
    (root / 'traceback.txt').write_text(traceback.format_exc())
    raise
finally:
    result['ended'] = time.time()
    (root / 'result.json').write_text(json.dumps(result, indent=2, sort_keys=True) + '\\n')
    archive = shutil.make_archive(str(root), 'zip', root_dir=root.parent, base_dir=root.name)
    print('Saved:', archive, flush=True)
'''
    notebook = {'nbformat': 4, 'nbformat_minor': 5, 'metadata': {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'}},
                'cells': [{'cell_type': 'markdown', 'id': 'intro', 'metadata': {}, 'source': ['# Synthetic CPU mapper preflight\n', 'Not a research experiment or GPU validation.']},
                          {'cell_type': 'code', 'id': 'run-preflight', 'metadata': {}, 'execution_count': None, 'outputs': [],
                           'source': ['FILES = ' + repr(payload) + '\n', *code.splitlines(keepends=True)]}]}
    slug = f'mapper-cpu-{tag}'
    meta = {'id': f'{owner}/{slug}', 'title': f'Mapper CPU {tag}', 'code_file': 'preflight.ipynb',
            'language': 'python', 'kernel_type': 'notebook', 'is_private': True, 'enable_gpu': False,
            'enable_internet': False, 'dataset_sources': [], 'competition_sources': [], 'kernel_sources': [], 'model_sources': []}
    dest = Path(destination)
    dest.mkdir(parents=True, exist_ok=False)
    (dest / 'preflight.ipynb').write_text(json.dumps(notebook, indent=1) + '\n')
    (dest / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2) + '\n')
    return payload


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--destination', required=True)
    parser.add_argument('--owner', default='alinikkhah2001')
    parser.add_argument('--tag', default='preflight1')
    args = parser.parse_args()
    print('Embedded files:', len(build(args.destination, args.owner, args.tag)))
