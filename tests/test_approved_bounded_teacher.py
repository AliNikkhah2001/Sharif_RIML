"""Local integration checks; semantic review and GPU execution are out of scope."""
import copy
import json
import os
import shutil
from pathlib import Path

import pytest
import torch

from src import build_real_teacher_kaggle as builder
from src import real_teacher_dataset as real
from src import t2i_approved_bounded as bounded
from src import teacher_dataset as td

ROOT = Path(__file__).resolve().parents[1]
ARTIFACT = ROOT / 'artifacts/t2i_compbench_automated_bounded_2026.json'


@pytest.fixture
def approved():
    raw = ARTIFACT.read_bytes()
    return raw, td._parse(raw)


@pytest.fixture
def source():
    value = os.environ.get('T2I_SOURCE')
    if not value:
        pytest.skip('set T2I_SOURCE to pinned T2I-CompBench checkout')
    return Path(value)


def encode(obj):
    return json.dumps(obj, ensure_ascii=False).encode()


def test_exact_bytes_and_explicit_design(approved, tmp_path):
    raw, manifest = approved
    bounded.require_approved_bytes(raw)
    with pytest.raises(ValueError, match='approved SHA-256'):
        bounded.require_approved_bytes(raw + b' ')
    with pytest.raises(ValueError, match='Unsupported manifest schema'):
        real.validate_teacher_manifest(raw, manifest, tmp_path, split_design='full-source')
    with pytest.raises(ValueError, match='unsupported split design'):
        real.validate_teacher_manifest(raw, manifest, tmp_path, split_design='unknown')
    with pytest.raises(ValueError, match='approved SHA-256'):
        real.validate_teacher_manifest(raw + b' ', manifest, tmp_path, split_design='approved-automated-bounded')
    with pytest.raises(ValueError, match='bytes'):
        real.validate_teacher_manifest(raw, {}, tmp_path, split_design='approved-automated-bounded')


def test_real_validation(approved, source):
    raw, manifest = approved
    real.validate_teacher_manifest(raw, manifest, source, split_design='approved-automated-bounded')


def test_source_hash_failure(approved, source, tmp_path):
    raw, manifest = approved
    shutil.copytree(source, tmp_path / 'source', ignore=shutil.ignore_patterns('.git'))
    corrupted = tmp_path / 'source/examples/dataset/color_train.txt'
    corrupted.write_bytes(corrupted.read_bytes() + b' ')
    with pytest.raises(ValueError, match='SHA-256 mismatch'):
        real.validate_teacher_manifest(raw, manifest, tmp_path / 'source', split_design='approved-automated-bounded')


@pytest.mark.parametrize('mutation, message', [
    ('selection_seed', 'selection seed'),
    ('source', 'source provenance'),
    ('text', 'Prompt text/hash'),
    ('source_line', 'source row mismatch'),
    ('group_id', 'lexical group ID'),
    ('noise_seed', 'seed derivation'),
    ('counts', 'counts mismatch'),
])
def test_structural_checks_independent_of_digest(approved, source, monkeypatch, mutation, message):
    _, manifest = approved
    changed = copy.deepcopy(manifest)
    if mutation == 'selection_seed':
        changed['selection_seed'] = '2027'
    elif mutation == 'source':
        changed['source']['revision'] = 'bad'
    elif mutation == 'text':
        changed['prompts'][0]['text'] += ' changed'
    elif mutation == 'source_line':
        changed['prompts'][0]['source_line'] += 1
    elif mutation == 'group_id':
        changed['prompts'][0]['group_id'] = 'bad'
    elif mutation == 'noise_seed':
        changed['prompts'][0]['noise_seeds'][0] = '0'
    else:
        changed['counts']['train']['color'] = 29
    # Deliberately bypass only the identity gate to test the independent checks.
    monkeypatch.setattr(bounded, 'require_approved_bytes', lambda raw: None)
    with pytest.raises(ValueError, match=message):
        bounded.validate_approved_bounded_manifest(encode(changed), changed, source)


def test_reject_two_rows_in_same_full_source_component(approved, source, monkeypatch):
    _, manifest = approved
    changed = copy.deepcopy(manifest)
    first, second = changed['prompts'][:2]
    assert first['split'] == second['split']
    original_group = bounded.base.group_prompts
    def combined(rows):
        groups = original_group(rows)
        if len(rows) != 3000:
            return groups
        ids = {first['id'], second['id']}
        selected = [g for g in groups if any(r['id'] in ids for r in g)]
        merged = sorted([r for g in selected for r in g], key=lambda r: r['id'])
        return [g for g in groups if g not in selected] + [merged]
    groups = combined(bounded.base.load_sources(source)[0])
    merged = next(g for g in groups if {first['id'], second['id']} <= {r['id'] for r in g})
    group_id = bounded.base.sha('\n'.join(r['id'] for r in merged).encode())
    first['group_id'] = second['group_id'] = group_id
    monkeypatch.setattr(bounded.base, 'group_prompts', combined)
    monkeypatch.setattr(bounded, 'require_approved_bytes', lambda raw: None)
    with pytest.raises(ValueError, match='multiple selections'):
        bounded.validate_approved_bounded_manifest(encode(changed), changed, source)


def test_builder_and_cpu_run_fail_closed(approved, source, tmp_path, monkeypatch):
    raw, _ = approved
    m = tmp_path / 'manifest.json'; m.write_bytes(raw)
    plan = tmp_path / 'plan.json'; plan.write_text('{}')
    with pytest.raises(ValueError, match='explicit split design'):
        builder.build(tmp_path / 'bad', m, plan)
    hashes = builder.build(tmp_path / 'notebook', m, plan, split_design='approved-automated-bounded')
    assert hashes['manifest.json'] == bounded.APPROVED_SHA256
    assert 't2i_approved_bounded.py' in hashes
    notebook = json.loads((tmp_path / 'notebook/real_teacher.ipynb').read_text())
    assert 'not exhaustive semantic review or a' in ''.join(notebook['cells'][0]['source'])
    assert "SPLIT_DESIGN = 'approved-automated-bounded'" in ''.join(notebook['cells'][1]['source'])
    assert "'--split-design', SPLIT_DESIGN" in ''.join(notebook['cells'][2]['source'])
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    with pytest.raises(RuntimeError, match='CUDA'):
        real.run(m, source, plan, tmp_path / 'output', split_design='approved-automated-bounded')
    status = json.loads((tmp_path / 'output/status.json').read_text())
    assert any('not exhaustive semantic review or a sealed holdout' in s for s in status['limitations'])
    m.write_bytes(raw + b' ')
    with pytest.raises(ValueError, match='approved SHA-256'):
        builder.build(tmp_path / 'bad-edit', m, plan, split_design='approved-automated-bounded')


def test_embedded_modules_support_standalone_import(approved, tmp_path):
    import subprocess
    import sys
    raw, _ = approved
    manifest = tmp_path / 'manifest'; manifest.write_bytes(raw)
    plan = tmp_path / 'plan'; plan.write_text('{}')
    builder.build(tmp_path / 'notebook', manifest, plan, split_design='approved-automated-bounded')
    notebook = json.loads((tmp_path / 'notebook/real_teacher.ipynb').read_text())
    namespace = {}
    exec(''.join(notebook['cells'][1]['source']), namespace)
    import base64
    code = tmp_path / 'code'; code.mkdir()
    for name, item in namespace['FILES'].items():
        (code / name).write_bytes(base64.b64decode(item['data']))
    subprocess.run([sys.executable, '-c', 'import real_teacher_dataset; import t2i_approved_bounded'],
                   cwd=code, check=True)


def test_merge_validates_before_reading_shards(approved, source, tmp_path):
    raw, _ = approved
    manifest = tmp_path / 'manifest'; manifest.write_bytes(raw)
    with pytest.raises(ValueError, match='no shards'):
        real.merge_shards([], manifest, source, tmp_path / 'output', split_design='approved-automated-bounded')
    manifest.write_bytes(raw + b' ')
    with pytest.raises(ValueError, match='approved SHA-256'):
        real.merge_shards([], manifest, source, tmp_path / 'output', split_design='approved-automated-bounded')
