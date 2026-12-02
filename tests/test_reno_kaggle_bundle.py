"""Local bundle/setup tests, not evidence of GPU or model compatibility."""
import json
from pathlib import Path
from types import SimpleNamespace
import zipfile

import pytest

from src import reno_kaggle_bundle as bundle


def test_archive_is_self_contained_and_detects_tampering(tmp_path):
    root = Path(__file__).resolve().parents[1]
    archive = tmp_path / 'code.zip'
    hashes = bundle.build_bundle(root, archive)
    with zipfile.ZipFile(archive) as z:
        z.extractall(tmp_path / 'unpacked')
    assert bundle.verify_bundle(tmp_path / 'unpacked') == hashes
    (tmp_path / 'unpacked/src/reno_teacher.py').write_text('tampered')
    with pytest.raises(ValueError, match='hash mismatch'):
        bundle.verify_bundle(tmp_path / 'unpacked')
    with pytest.raises(FileExistsError):
        bundle.build_bundle(root, archive)


def test_prepare_rebases_manifest_checks_wheels_and_installs_bpe(tmp_path, monkeypatch):
    staging = tmp_path / 'stage'
    (staging / 'environment').mkdir(parents=True)
    (staging / 'hps_tokenizer').mkdir()
    (staging / 'memsave_source').mkdir()
    wheel = staging / 'environment/synthetic.whl'
    wheel.write_bytes(b'wheel')
    source = staging / 'hps_tokenizer/bpe_simple_vocab_16e6.txt.gz'
    source.write_bytes(b'bpe')
    manifest = {'checkout': '/other/reno', 'roots': {'hps_tokenizer': '/other/hps_tokenizer'},
                'hashes': {'hps_tokenizer': {source.name: bundle.sha256(source)}}}
    (staging / 'manifest.json').write_text(json.dumps(manifest))
    monkeypatch.setattr(bundle, 'WHEELS', {wheel.name: bundle.sha256(wheel)})
    monkeypatch.setattr(bundle, '_check_memsave', lambda _: None)
    package = tmp_path / 'installed/hpsv2'
    package.mkdir(parents=True)
    monkeypatch.setattr(bundle.importlib.util, 'find_spec', lambda _: SimpleNamespace(submodule_search_locations=[str(package)]))
    monkeypatch.setattr(bundle.subprocess, 'run', lambda *a, **kw: SimpleNamespace(stdout='ok', returncode=0))
    result = bundle.prepare(staging, tmp_path / 'out', install=False)
    rebased = json.loads(result.read_text())
    assert rebased['checkout'] == str(staging / 'reno')
    assert rebased['roots']['hps_tokenizer'] == str(staging / 'hps_tokenizer')
    assert (package / 'src/open_clip' / source.name).read_bytes() == b'bpe'
    assert json.loads((result.parent / 'setup.json').read_text())['status'] == 'prepared_unverified'


def test_failed_setup_preserves_error(tmp_path):
    with pytest.raises(FileNotFoundError):
        bundle.prepare(tmp_path / 'missing', tmp_path / 'out', install=False)
    report = json.loads((tmp_path / 'out/setup.json').read_text())
    assert report['status'] == 'failed'
    assert report['error_type'] == 'FileNotFoundError'
    assert (tmp_path / 'out/setup-traceback.txt').is_file()
