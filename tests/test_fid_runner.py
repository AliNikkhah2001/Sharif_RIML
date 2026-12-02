"""Plumbing and optional upstream backend checks, not FID research evidence."""
import json
import os
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import fid_runner as runner
import build_fid_kaggle as builder


def test_notebook_cpu_execution_failure_artifacts(tmp_path):
    import ast
    import hashlib
    import nbformat
    dest = tmp_path / 'bundle'
    digest = builder.build(dest)
    notebook = nbformat.read(dest / 'fid.ipynb', as_version=4)
    nbformat.validate(notebook)
    scope = {}
    for cell in notebook.cells:
        if cell.cell_type == 'code':
            ast.parse(cell.source)
            assert cell.execution_count is None and not cell.outputs
    exec(notebook.cells[1].source, scope)
    assert hashlib.sha256(scope['code']).hexdigest() == digest
    run = notebook.cells[2].source.replace("Path('/kaggle/working/fid-run-001')", f'Path({str(tmp_path / "fid-run-001")!r})')
    with pytest.raises(ValueError, match='Configure'):
        exec(run, scope)
    out = tmp_path / 'fid-run-001'
    assert json.loads((out / 'state.json').read_text())['status'] == 'failed'
    inventory = json.loads((out / 'artifact_inventory.json').read_text())['files']
    assert inventory['fid_runner.py']['sha256'] == digest
    assert inventory['state.json']['sha256'] == runner.file_hash(out / 'state.json')
    assert 'traceback.txt' in inventory


def test_notebook_cpu_success_orchestration_is_synthetic(tmp_path, monkeypatch):
    import nbformat
    import subprocess
    dest = tmp_path / 'bundle'
    builder.build(dest)
    notebook = nbformat.read(dest / 'fid.ipynb', as_version=4)
    scope = {}
    exec(notebook.cells[1].source, scope)
    def fake_run(command, **kwargs):
        assert command[command.index('--device') + 1] == 'cpu'
        Path(command[command.index('--output') + 1]).write_text('{"synthetic": true}\n')
        kwargs['stdout'].write('synthetic subprocess, not a FID result\n')
        return subprocess.CompletedProcess(command, 0)
    monkeypatch.setattr(subprocess, 'run', fake_run)
    run = notebook.cells[2].source.replace("Path('/kaggle/working/fid-run-001')", f'Path({str(tmp_path / "run")!r})')
    run = run.replace("'/kaggle/input/REPLACE/", "'/synthetic/").replace("device, timeout_seconds = 'cuda'", "device, timeout_seconds = 'cpu'")
    exec(run, scope)
    out = tmp_path / 'run'
    assert json.loads((out / 'state.json').read_text())['status'] == 'completed'
    assert json.loads((out / 'fid-result.json').read_text()) == {'synthetic': True}
    assert 'fid-result.json' in json.loads((out / 'artifact_inventory.json').read_text())['files']


def make_images(root, n=4):
    root.mkdir()
    for i in range(n):
        Image.new('RGB', (16, 16), (i * 50, i * 30, i * 10)).save(root / f'{i}.png')


def test_selection_deterministic_hash_and_bad_inputs(tmp_path):
    root = tmp_path / 'imgs'
    make_images(root)
    a = runner.image_inventory(root, 3, 14, 'real')
    b = runner.image_inventory(root, 3, 14, 'real')
    assert a[3] == b[3]
    assert len({r['name'] for r in a[3]}) == 3
    assert a[3][0]['sha256'] == runner.file_hash(a[2][0])
    for count, seed in ((5, 1), (1, 1), (3, -1), (3, True)):
        with pytest.raises(ValueError):
            runner.image_inventory(root, count, seed, 'real')
    (root / 'link.png').symlink_to(root / '0.png')
    with pytest.raises(ValueError, match='symlinks'):
        runner.image_inventory(root, 2, 1, 'real')


def test_pinned_weights_reject_mismatch(tmp_path):
    p = tmp_path / 'bad.pth'
    p.write_bytes(b'incorrect')
    with pytest.raises(ValueError, match='weights SHA-256'):
        runner.build_model(p, 'cpu')


def test_evaluation_metadata_and_mutation_detection(tmp_path):
    import pytorch_fid.fid_score as fid
    real, gen = tmp_path / 'real', tmp_path / 'generated'
    make_images(real)
    make_images(gen)
    params = dict(real_count=3, generated_count=3, seed=7, weights='unused', provenance={'real': 'fixture'})
    def stats(paths, model, **kwargs):
        assert len(paths) == 3 and kwargs['dims'] == 2048
        return np.zeros(2), np.eye(2)
    with patch.object(runner, 'build_model', return_value=object()), patch.object(fid, 'calculate_activation_statistics', side_effect=stats):
        result = runner.evaluate(real, gen, **params)
        assert result['fid'] == pytest.approx(0)
        assert result['selection']['real']['count'] == 3
        assert '180 images are insufficient' in result['interpretation']
        assert result['backend']['weights_sha256'] == runner.WEIGHTS_SHA256
        json.dumps(result, allow_nan=False)
        with pytest.raises(ValueError, match='distinct'):
            runner.evaluate(real, real, **params)
    def mutate(paths, model, **kwargs):
        Path(paths[0]).write_bytes(b'modified')
        return np.zeros(2), np.eye(2)
    with patch.object(runner, 'build_model', return_value=object()), patch.object(fid, 'calculate_activation_statistics', side_effect=mutate):
        with pytest.raises(RuntimeError, match='changed'):
            runner.evaluate(real, gen, **params)


@pytest.mark.skipif(not os.environ.get('FID_TEST_WEIGHTS'), reason='set FID_TEST_WEIGHTS to verified upstream weights for real Inception smoke')
def test_actual_upstream_inception_extraction(tmp_path):
    import pytorch_fid.fid_score as fid
    root = tmp_path / 'images'
    make_images(root, n=2)
    model = runner.build_model(os.environ['FID_TEST_WEIGHTS'], 'cpu')
    paths = sorted(root.glob('*.png'))
    activations = fid.get_activations(paths, model, batch_size=2, dims=2048, device='cpu', num_workers=0)
    assert activations.shape == (2, 2048)
    assert np.isfinite(activations).all()
    assert not np.array_equal(activations[0], activations[1])


@pytest.mark.skipif(not os.environ.get('FID_TEST_WEIGHTS'), reason='set FID_TEST_WEIGHTS for full real-backend smoke')
def test_actual_directory_runner(tmp_path):
    real, gen = tmp_path / 'real', tmp_path / 'generated'
    make_images(real, n=2)
    make_images(gen, n=2)
    result = runner.evaluate(real, gen, real_count=2, generated_count=2, seed=1,
                             weights=os.environ['FID_TEST_WEIGHTS'], batch_size=2,
                             provenance={'real': 'synthetic fixture', 'generated': 'synthetic fixture'})
    assert np.isfinite(result['fid'])
    assert result['selection']['real']['count'] == 2
    assert result['selection']['generated']['count'] == 2
    assert result['backend']['feature_dimension'] == 2048
