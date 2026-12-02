"""Local staging tests use synthetic bytes only; no model code is executed."""
import hashlib
import io

import pytest

from src import stage_reno_inputs as staging


def entry(data, algorithm='sha256'):
    expected = (hashlib.sha256(data).hexdigest() if algorithm == 'sha256' else
                hashlib.sha1(f'blob {len(data)}\0'.encode() + data).hexdigest())
    return {'role': 'test', 'name': 'nested/file', 'size': len(data),
            'algorithm': algorithm, 'expected': expected, 'url': 'https://example.invalid/data'}


@pytest.mark.parametrize('algorithm', ['sha256', 'git-sha1'])
def test_verify_hash_and_size(tmp_path, algorithm):
    data = b'synthetic input'
    path = tmp_path / 'data'
    path.write_bytes(data)
    assert staging.verify(path, entry(data, algorithm)) == hashlib.sha256(data).hexdigest()
    path.write_bytes(b'damaged')
    with pytest.raises(ValueError, match='integrity'):
        staging.verify(path, entry(data, algorithm))


def test_download_is_verified_before_publish(tmp_path, monkeypatch):
    data = b'synthetic input'
    monkeypatch.setattr(staging.urllib.request, 'urlopen', lambda *a, **k: io.BytesIO(data))
    expected = entry(data)
    assert staging.acquire_file(tmp_path, expected) == hashlib.sha256(data).hexdigest()
    assert (tmp_path / 'test/nested/file').read_bytes() == data
    (tmp_path / 'test/nested/file').unlink()
    monkeypatch.setattr(staging.urllib.request, 'urlopen', lambda *a, **k: io.BytesIO(b'not right'))
    with pytest.raises(ValueError, match='integrity'):
        staging.acquire_file(tmp_path, expected)
    assert not (tmp_path / 'test/nested/file').exists()
    assert not list((tmp_path / 'test/nested').glob('.download-*'))


def test_existing_corrupt_file_is_not_replaced(tmp_path):
    target = tmp_path / 'test/nested/file'
    target.parent.mkdir(parents=True)
    target.write_bytes(b'bad')
    with pytest.raises(ValueError, match='integrity'):
        staging.acquire_file(tmp_path, entry(b'good'))
    assert target.read_bytes() == b'bad'


def test_inventory_declares_every_loader_required_file():
    from src.reno_loader_preflight import REQUIRED
    from src.reno_local_constructors import EXTRA_REQUIRED
    for role, (_, _, names) in staging.SOURCES.items():
        assert REQUIRED[role] | EXTRA_REQUIRED.get(role, frozenset()) <= set(names)
    assert staging.BPE_BLOB and len(staging.BPE_REV) == 40


def test_manifest_runtime_mount_is_rewritten(tmp_path, monkeypatch):
    data = b'test'
    item = entry(data)
    item['observed_sha256'] = hashlib.sha256(data).hexdigest()
    (tmp_path / 'test/nested').mkdir(parents=True)
    (tmp_path / 'test/nested/file').write_bytes(data)
    (tmp_path / 'environment').mkdir()
    (tmp_path / 'environment/environment.lock').write_text('incomplete')
    monkeypatch.setattr(staging, 'SOURCES', {'test': ('test', 'a' * 40, ['nested/file'])})
    monkeypatch.setattr(staging, 'checkout', lambda *args: None)
    from pathlib import Path
    result = staging.create_manifest(tmp_path, {'files': [item], 'revisions': {'test': 'a' * 40}}, Path('/kaggle/input/staging'))
    assert result['checkout'] == '/kaggle/input/staging/reno'
    assert result['roots']['test'] == '/kaggle/input/staging/test'
    assert result['hashes']['test']['nested/file'] == item['observed_sha256']
    assert 'INCOMPLETE' in result['environment_note']
