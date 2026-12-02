import base64
import hashlib
import io
import json
import shutil
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import build_reno_kaggle_runner as runner
import reno_kaggle_bundle as bundle


def test_runner_builds_distinct_modes(tmp_path, monkeypatch):
    staging = tmp_path / 'data/raw/reno-staging'
    staging.mkdir(parents=True)
    (staging / 'provenance.json').write_text(json.dumps({'files': [], 'total_bytes': 0}))
    src = tmp_path / 'src'
    src.mkdir()
    (src / 'stage_reno_inputs.py').write_text('# test stager\n')
    monkeypatch.setattr(runner, 'ROOT', tmp_path)
    monkeypatch.setattr(runner, 'STAGING', staging)
    monkeypatch.setattr(runner, 'build_bundle', lambda root, code: code.write_bytes(b'test bundle'))
    for mode in ('joint', 'sequential'):
        runner.build(mode)
        directory = tmp_path / f'notebooks/kaggle_reno_{mode}'
        metadata = json.loads((directory / 'kernel-metadata.json').read_text())
        notebook = json.loads((directory / metadata['code_file']).read_text())
        assert metadata['id'].endswith(f'reno-{mode}-gpu-diagnostic')
        assert metadata['enable_gpu'] is True
        assert f"DIAGNOSTIC_MODE = '{mode}'" in ''.join(notebook['cells'][1]['source'])
        assert 'run(manifest, root / \'diagnostic\', DIAGNOSTIC_MODE)' in ''.join(notebook['cells'][2]['source'])


def test_generated_notebooks_embed_current_diagnostic(tmp_path, monkeypatch):
    root = Path(__file__).resolve().parents[1]
    src = tmp_path / 'src'
    src.mkdir()
    for name in (*bundle.CODE, 'stage_reno_inputs.py'):
        shutil.copyfile(root / 'src' / name, src / name)
    notebook_dir = tmp_path / 'notebooks'
    notebook_dir.mkdir()
    shutil.copyfile(root / 'notebooks/kaggle_reno_gpu_diagnostic.ipynb',
                    notebook_dir / 'kaggle_reno_gpu_diagnostic.ipynb')
    staging = tmp_path / 'data/raw/reno-staging'
    staging.mkdir(parents=True)
    (staging / 'provenance.json').write_text(json.dumps({'files': [], 'total_bytes': 0}))
    monkeypatch.setattr(runner, 'ROOT', tmp_path)
    monkeypatch.setattr(runner, 'STAGING', staging)
    for mode in ('joint', 'sequential'):
        runner.build(mode)
        notebook = json.loads((notebook_dir / f'kaggle_reno_{mode}' / f'reno_{mode}.ipynb').read_text())
        namespace = {}
        exec(''.join(notebook['cells'][1]['source']), namespace)
        archive = base64.b64decode(namespace['CODE_B64'], validate=True)
        assert hashlib.sha256(archive).hexdigest() == namespace['CODE_SHA256']
        with zipfile.ZipFile(io.BytesIO(archive)) as z:
            diagnostic_source = z.read('src/reno_kaggle_diagnostic.py')
            manifest = json.loads(z.read('bundle-sha256.json'))
        assert diagnostic_source == (src / 'reno_kaggle_diagnostic.py').read_bytes()
        assert hashlib.sha256(diagnostic_source).hexdigest() == manifest['src/reno_kaggle_diagnostic.py']


def test_existing_runners_embed_current_diagnostic():
    root = Path(__file__).resolve().parents[1]
    expected = (root / 'src/reno_kaggle_diagnostic.py').read_bytes()
    for mode in ('joint', 'sequential'):
        path = root / f'notebooks/kaggle_reno_{mode}/reno_{mode}.ipynb'
        notebook = json.loads(path.read_text())
        namespace = {}
        exec(''.join(notebook['cells'][1]['source']), namespace)
        archive = base64.b64decode(namespace['CODE_B64'], validate=True)
        assert hashlib.sha256(archive).hexdigest() == namespace['CODE_SHA256']
        with zipfile.ZipFile(io.BytesIO(archive)) as z:
            source = z.read('src/reno_kaggle_diagnostic.py')
            manifest = json.loads(z.read('bundle-sha256.json'))
        assert source == expected
        assert hashlib.sha256(source).hexdigest() == manifest['src/reno_kaggle_diagnostic.py']
