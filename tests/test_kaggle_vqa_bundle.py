"""Static bundle and CPU upstream compatibility checks; no GPU, weights or network."""
import ast
import hashlib
import json
from pathlib import Path
import sys

import nbformat
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import build_kaggle_vqa_bundle as builder
import kaggle_vqa_diagnostic as runner


def test_bundle_matches_builder_and_embedded_sources(tmp_path, monkeypatch):
    monkeypatch.setattr(builder, 'DEST', tmp_path / 'bundle')
    hashes = builder.build()
    notebook = nbformat.read(builder.DEST / 'official_vqa.ipynb', as_version=4)
    nbformat.validate(notebook)
    cells = {c.id: c for c in notebook.cells}
    for cell in notebook.cells:
        if cell.cell_type == 'code':
            assert cell.execution_count is None and not cell.outputs
            ast.parse(cell.source)
    scope = {}
    exec(cells['embedded-modules'].source, scope)
    for name, data in scope['MODULES'].items():
        assert hashlib.sha256(data.encode()).hexdigest() == hashes[name]
        assert data == (ROOT / 'src' / name).read_text()
    metadata = json.loads((builder.DEST / 'kernel-metadata.json').read_text())
    assert metadata['kernel_sources'] == []
    import base64
    baseline_scope = {}
    exec(cells['baseline-data'].source, baseline_scope)
    assert hashlib.sha256(base64.b64decode(baseline_scope['BASELINE_PNG_B64'])).hexdigest() == runner.BASELINE_SHA256
    report = json.loads(base64.b64decode(baseline_scope['BASELINE_REPORT_B64']))
    assert report['image_sha256'] == runner.BASELINE_SHA256
    assert metadata['code_file'] == 'official_vqa.ipynb'
    assert "CHECKPOINT_SHA256 = '7a7d546209f1ccfa8b3cd3a0138c53e0d1e95e4a4bc280bef8f67e20fe4925ae'" in cells['configuration'].source
    assert 'storage.googleapis.com/sfr-vision-language-research/BLIP/models/' in cells['configuration'].source
    assert 'weights_only=True' in cells['overview'].source
    assert 'not an independently published signed Salesforce checksum' in cells['overview'].source
    assert "h.hexdigest() != CHECKPOINT_SHA256" in cells['stage'].source
    assert cells['stage'].source.index('h.hexdigest() != CHECKPOINT_SHA256') < cells['stage'].source.index("'-m', 'pip'")
    assert 'kernels push' not in '\n'.join(c.source for c in notebook.cells)
    assert "'-m', 'pip', 'check'" in cells['stage'].source
    # Execute the generated setup on CPU, interrupting its first download.
    import urllib.request
    def stop_download(*args, **kwargs):
        raise OSError('synthetic offline failure')
    monkeypatch.setattr(urllib.request, 'urlopen', stop_download)
    scope = {}
    for name in ('configuration', 'embedded-modules', 'baseline-data'):
        exec(cells[name].source, scope)
    stage = cells['stage'].source.replace("Path('/kaggle/working')", f'Path({str(tmp_path)!r})')
    with pytest.raises(OSError, match='synthetic offline failure'):
        exec(stage, scope)
    staged = tmp_path / 'vqa_synthetic_001-stage'
    assert hashlib.sha256((staged / 'baseline.png').read_bytes()).hexdigest() == runner.BASELINE_SHA256
    assert json.loads((staged / 'stage-status.json').read_text())['status'] == 'failed'
    assert (staged / 'stage-traceback.txt').exists()


def test_pinned_source_patch_does_not_change_score(tmp_path):
    import shutil
    source = Path('/tmp/riml-t2i-compbench-prompt-source')
    if not source.is_dir():
        pytest.skip('pinned upstream checkout unavailable')
    runner.verify_checkout(source)
    work = tmp_path / 'eval'
    shutil.copytree(source / 'BLIPvqa_eval', work)
    result = runner._adapt_source(work, Path('/tmp/trusted.pth'), Path('/tmp/bert'))
    assert set(result['files']) == {
        'models/blip.py', 'models/blip_vqa.py', 'models/vit.py', 'models/med.py',
        'BLIP/train_vqa_func.py', 'configs/vqa.yaml',
    }
    assert 'apply_chunking_to_forward' in (work / 'models/med.py').read_text()
    assert 'pytorch_utils' in (work / 'models/med.py').read_text()
    assert '_RuamelYAML' in (work / 'BLIP/train_vqa_func.py').read_text()
    assert 'float(config[_k])' in (work / 'BLIP/train_vqa_func.py').read_text()
    assert (work / 'BLIP_vqa.py').read_bytes() == (source / 'BLIPvqa_eval/BLIP_vqa.py').read_bytes()
    blip = (work / 'models/blip.py').read_text()
    assert 'weights_only=True' in blip and 'Network checkpoint loading is disabled' in blip
    assert "local_files_only=True" in blip
    assert 'CHECKPOINT_MISSING_KEYS' in (work / 'models/blip_vqa.py').read_text()
    ast.parse(blip)
    ast.parse((work / 'models/blip_vqa.py').read_text())
    with pytest.raises(ValueError, match='unexpected upstream source'):
        runner._adapt_source(work, Path('/tmp/trusted.pth'), Path('/tmp/bert'))
