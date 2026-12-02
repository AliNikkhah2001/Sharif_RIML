"""Notebook validation and embedded CPU-only synthetic executions."""
import base64
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import nbformat
import pytest

from src import build_research_kaggle as builder


@pytest.mark.parametrize('path', range(1, 6))
def test_embedded_notebook_runs_synthetic(path, tmp_path):
    destination = tmp_path / 'notebook'
    builder.build(destination, path=path, owner='example', tag='smoke', trial=1 if path == 1 else 0)
    notebook = nbformat.read(destination / f'path{path}.ipynb', as_version=4)
    nbformat.validate(notebook)
    for cell in notebook.cells:
        if cell.cell_type == 'code': compile(cell.source, '<notebook>', 'exec')
    env = {}
    exec(notebook.cells[1].source, env)
    for entry in env['FILES'].values():
        assert hashlib.sha256(base64.b64decode(entry['data'])).hexdigest() == entry['sha256']
    code = notebook.cells[2].source.replace("Path('/kaggle/working')", f'Path({str(tmp_path / "work")!r})')
    runner = tmp_path / 'run.py'
    runner.write_text(notebook.cells[1].source + '\n' + code)
    subprocess.run([sys.executable, str(runner)], check=True, timeout=120, env={**os.environ, 'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1'})
    root = tmp_path / 'work' / f'research-path-{path}-trial-{1 if path == 1 else 0}'
    assert json.loads((root / 'workflow-status.json').read_text())['status'] == 'complete'
    assert json.loads((root / 'workflow-status.json').read_text())['synthetic_not_research']
    for name, digest in json.loads((root / 'checksums.json').read_text()).items():
        assert hashlib.sha256((root / name).read_bytes()).hexdigest() == digest
    assert (root / 'environment.json').exists()
    assert (Path(str(root) + '.zip')).exists()
    assert list((root / 'trial').glob('*.pt'))


@pytest.mark.parametrize('path', [3, 5])
def test_cli_interruption_then_embedded_notebook_resume(path, tmp_path):
    destination = tmp_path / 'notebook'
    builder.build(destination, path=path, owner='example', tag='resume', mode='synthetic', resume_mount='/kaggle/input/prior/last.pt')
    nb = nbformat.read(destination / f'path{path}.ipynb', as_version=4)
    env = {}; exec(nb.cells[1].source, env)
    work = tmp_path / 'work'; work.mkdir()
    code = work / 'cli-code'; code.mkdir()
    for name, entry in env['FILES'].items():
        dest = code / name; dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(base64.b64decode(entry['data']))
    (code / 'src' / '__init__.py').write_text('')
    from src import research_kaggle_runtime as rt
    fixture, _ = rt.make_fixture(tmp_path / 'fixture')
    config_name = {3: 'path3_sweep.json', 5: 'path5_sweep.json'}[path]
    config = rt.smoke_config(path, json.loads((code / 'configs' / config_name).read_text()))
    cfg = tmp_path / 'cfg.json'; cfg.write_text(json.dumps(config))
    module = {3:'src.path3_refinement', 5:'src.path5_experiment'}[path]
    cmd = [sys.executable, '-m', module, '--data', str(fixture), '--config', str(cfg), '--trial', '0', '--output', str(tmp_path / 'partial'), '--device', 'cpu', '--stop-after-steps', '1']
    cmd += ['--mode', 'synthetic-fixture'] if path == 3 else ['--fixture']
    subprocess.run(cmd, cwd=code, check=True, timeout=90, env={**os.environ, 'PYTHONPATH': str(code), 'OMP_NUM_THREADS': '1'})
    env['SETTINGS']['resume_mount'] = str(tmp_path / 'partial' / 'last.pt')
    notebook_code = nb.cells[2].source.replace("Path('/kaggle/working')", f'Path({str(work)!r})')
    runner = tmp_path / 'resume.py'
    runner.write_text('FILES = ' + repr(env['FILES']) + '\nSETTINGS = ' + repr(env['SETTINGS']) + '\n' + notebook_code)
    subprocess.run([sys.executable, str(runner)], check=True, timeout=120, env={**os.environ, 'OMP_NUM_THREADS': '1'})
    root = work / f'research-path-{path}-trial-0'
    assert json.loads((root / 'trial' / 'metrics.json').read_text())['status'] == 'complete'
    assert '--resume' in json.loads((root / 'command.json').read_text())['argv']


def test_validation_and_real_protocol_preserved(tmp_path):
    with pytest.raises(ValueError, match='resume'):
        builder.build(tmp_path / 'bad', path=1, owner='example', tag='a', mode='real', resume_mount='/kaggle/input/old/last.pt')
    with pytest.raises(ValueError, match='mount'):
        builder.build(tmp_path / 'bad2', path=2, owner='example', tag='a', mode='real', export_mount='/tmp/data')
    builder.build(tmp_path / 'ok', path=2, owner='example', tag='a', mode='real', dataset_sources=['owner/export'])
    env = {}; nb = nbformat.read(tmp_path / 'ok' / 'path2.ipynb', as_version=4); exec(nb.cells[1].source, env)
    assert base64.b64decode(env['FILES']['configs/path2_sweep.json']['data']) == (builder.ROOT / 'configs/path2_sweep.json').read_bytes()
    metadata = json.loads((tmp_path / 'ok' / 'kernel-metadata.json').read_text())
    assert not metadata['enable_internet'] and not metadata['enable_gpu']
    assert metadata['dataset_sources'] == ['owner/export']
    assert metadata['title'].lower().replace(' ', '-') == metadata['id'].split('/')[1]
