"""Build, but never submit, the paired upstream-control Kaggle notebook."""
import base64
import hashlib
import json
from pathlib import Path
import tempfile

from reno_kaggle_bundle import build_bundle

ROOT = Path(__file__).resolve().parents[1]


def cell(kind, source, ident):
    result = {'cell_type': kind, 'id': ident, 'metadata': {}, 'source': source.splitlines(keepends=True)}
    if kind == 'code':
        result.update(execution_count=None, outputs=[])
    return result


def build(destination=None):
    dest = Path(destination) if destination else ROOT / 'notebooks/kaggle_reno_upstream_control'
    plan = json.loads((ROOT / 'data/raw/reno-staging/provenance.json').read_text())
    with tempfile.TemporaryDirectory() as temp:
        bundle = Path(temp) / 'bundle.zip'
        build_bundle(ROOT, bundle)
        blobs = {'BUNDLE': bundle.read_bytes(),
                 'STAGER': (ROOT / 'src/stage_reno_inputs.py').read_bytes(),
                 'CONTROL': (ROOT / 'src/reno_upstream_control.py').read_bytes()}
    embedded = ''.join(f'{name}_B64 = {base64.b64encode(data).decode()!r}\n{name}_SHA256 = {hashlib.sha256(data).hexdigest()!r}\n' for name, data in blobs.items())
    embedded += 'PLAN = ' + repr(plan) + '\n'
    overview = '''# Controlled upstream trainer vs adapter: one point

Not teacher generation or a trajectory. Both arms use the same pinned staged weights,
patched local constructors, exact saved latent, prompt, guidance 0, and reward weights
5/1/1/0.05 (CLIP 1, not upstream CLI default). The reference executes the pinned
upstream trainer using a guidance/size proxy; component tests isolate the source
objective. No upstream-constructor or unpatched-equivalence claim is made. Network
staging downloads approximately 18.2 GB; pip dependencies are not fully locked. This
builder does not submit the notebook. Review all output logs before sharing.
'''
    runner = r'''import base64, hashlib, json, os, shutil, subprocess, sys, tempfile, traceback, zipfile
from pathlib import Path
root = Path('/kaggle/working/reno-upstream-control')
root.mkdir(exist_ok=False)
staging = Path(tempfile.mkdtemp(prefix='reno-control-inputs-'))
try:
    gpu = subprocess.run(['nvidia-smi', '--query-gpu=uuid,name,memory.total,memory.used,driver_version', '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=10)
    (root / 'nvidia-smi.txt').write_text(gpu.stdout + gpu.stderr)
    decoded = {}
    for name in ('BUNDLE', 'STAGER', 'CONTROL'):
        data = base64.b64decode(globals()[name + '_B64'], validate=True)
        if hashlib.sha256(data).hexdigest() != globals()[name + '_SHA256']:
            raise ValueError('embedded digest mismatch: ' + name)
        decoded[name] = data
    code = root / 'code'; code.mkdir()
    archive = root / 'bundle.zip'; archive.write_bytes(decoded['BUNDLE'])
    with zipfile.ZipFile(archive) as z:
        z.extractall(code)
    (code / 'src' / 'stage_reno_inputs.py').write_bytes(decoded['STAGER'])
    (code / 'src' / 'reno_upstream_control.py').write_bytes(decoded['CONTROL'])
    sys.path.insert(0, str(code / 'src'))
    import stage_reno_inputs as stager
    from reno_kaggle_bundle import prepare, verify_bundle
    verify_bundle(code)
    stager.stage(staging, PLAN)
    stager.create_manifest(staging, PLAN)
    manifest = prepare(staging, root / 'setup', install=True)
    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', USE_TF='0', USE_FLAX='0')
    from reno_upstream_control import run
    run(manifest, root / 'diagnostic')
except BaseException:
    (root / 'notebook-traceback.txt').write_text(traceback.format_exc())
    raise
finally:
    shutil.rmtree(staging, ignore_errors=True)
    archive = shutil.make_archive(str(root), 'zip', root_dir=root.parent, base_dir=root.name)
    print('Preserved output:', archive)
'''
    notebook = {'cells': [cell('markdown', overview, 'overview'), cell('code', embedded, 'embedded'), cell('code', runner, 'run')],
                'metadata': {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'}, 'language_info': {'name': 'python'}},
                'nbformat': 4, 'nbformat_minor': 5}
    metadata = {'id': 'alinikkhah2001/reno-upstream-control', 'title': 'ReNO Upstream Control',
                'code_file': 'reno_upstream_control.ipynb', 'language': 'python', 'kernel_type': 'notebook',
                'is_private': True, 'enable_gpu': True, 'enable_internet': True, 'dataset_sources': [],
                'competition_sources': [], 'kernel_sources': [], 'model_sources': []}
    dest.mkdir(parents=True, exist_ok=True)
    (dest / 'reno_upstream_control.ipynb').write_text(json.dumps(notebook, indent=1) + '\n')
    (dest / 'kernel-metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
    print(json.dumps({'notebook': str(dest / 'reno_upstream_control.ipynb'),
                      'digests': {name: hashlib.sha256(data).hexdigest() for name, data in blobs.items()},
                      'staged_input_bytes': plan['total_bytes']}))


if __name__ == '__main__':
    build()
