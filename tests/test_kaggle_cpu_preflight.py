"""Checks the embedded CPU preflight; this is not a GPU validation."""
import json
import os
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from build_kaggle_cpu_preflight import build


def test_embedded_notebook_executes_and_archives(tmp_path):
    dest = tmp_path / 'bundle'
    build(dest, 'testowner', 'cpu-test')
    nb = json.loads((dest / 'preflight.ipynb').read_text())
    meta = json.loads((dest / 'kernel-metadata.json').read_text())
    assert meta['enable_gpu'] is False and meta['enable_internet'] is False
    assert nb['nbformat'] == 4
    source = ''.join(nb['cells'][1]['source'])
    compile(source, 'preflight.ipynb', 'exec')
    test_root = tmp_path / 'runtime'
    env = dict(os.environ, MAPPER_PREFLIGHT_ROOT=str(test_root))
    result = subprocess.run([sys.executable, '-c', source], env=env, capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stdout + result.stderr
    report = json.loads((test_root / 'result.json').read_text())
    assert report['status'] == 'passed'
    assert 'passed' in (test_root / 'test.log').read_text()
    assert (tmp_path / 'runtime.zip').is_file()
