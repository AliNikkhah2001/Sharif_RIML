import base64
import builtins
import copy
import hashlib
import json
import re
import sys
import types
import subprocess
from pathlib import Path

import pytest

from src import clone_real_teacher_kaggle as clone


def fixture(tmp_path, source_as_list=False):
    source = tmp_path / 'pulled'
    source.mkdir()
    output = tmp_path / 'output'
    (output / 'teacher-old-shard-1-of-2/dataset').mkdir(parents=True)
    (output / 'teacher-old-shard-1-of-2/dataset/partial.json').write_bytes(b'{"progress":49}\n')
    (output / 'teacher-old-shard-1-of-2/setup.log').write_bytes(b'original log\n')
    files = {name: {'data': base64.b64encode(value).decode(), 'sha256': hashlib.sha256(value).hexdigest()}
             for name, value in {'real_teacher_dataset.py': b'def restore_shard(): pass\n',
                                 'manifest.json': b'{"prompts":[]}\n', 'plan.json': b'{}\n'}.items()}
    setup = (f'FILES = {files!r}\nMODE = "joint"\nSPLIT_DESIGN = "approved-automated-bounded"\n'
             'SPLITS = ["train", "validation"]\nWALL_SECONDS = 3300.0\nSHARD_INDEX = 1\n'
             'SHARD_COUNT = 2\nRUN_TAG = "old"\nRESUME_MOUNT = None\n')
    notebook = {'nbformat': 4, 'nbformat_minor': 5, 'metadata': {}, 'cells': [
        {'id': 'overview', 'cell_type': 'markdown', 'metadata': {}, 'source': 'provenance'},
        {'id': 'embedded', 'cell_type': 'code', 'metadata': {}, 'source': setup.splitlines(True) if source_as_list else setup,
         'outputs': [], 'execution_count': None},
        {'id': 'run', 'cell_type': 'code', 'metadata': {}, 'source': 'if RESUME_MOUNT:\n    restore_shard(RESUME_MOUNT, None)\n',
         'outputs': [], 'execution_count': None}]}
    metadata = {'id': 'owner/exploratory-teacher', 'id_no': 123, 'title': 'Exploratory Teacher',
                'code_file': 'original.ipynb', 'kernel_type': 'notebook', 'language': 'python',
                'is_private': True, 'enable_gpu': True, 'enable_internet': True,
                'dataset_sources': [], 'kernel_sources': [], 'competition_sources': [], 'model_sources': [],
                'docker_image': 'pinned-image', 'machine_shape': 'NvidiaTeslaT4'}
    (source / 'original.ipynb').write_text(json.dumps(notebook))
    (source / 'kernel-metadata.json').write_text(json.dumps(metadata))
    return source, output, notebook, metadata


def run(tmp_path, source, output, **changes):
    args = dict(run_tag='resume-2026', resume_mount='/kaggle/input/exploratory-teacher/teacher-old-shard-1-of-2/dataset',
                kernel_source='owner/exploratory-teacher', original_output=output)
    args.update(changes)
    return clone.clone(source, tmp_path / 'new', tmp_path / 'preserved', **args)


@pytest.mark.parametrize('source_as_list', [False, True])
def test_clone_preserves_exact_source_and_original_output(tmp_path, source_as_list):
    source, output, original, metadata = fixture(tmp_path, source_as_list)
    report = run(tmp_path, source, output)
    new = json.loads((tmp_path / 'new/original.ipynb').read_text())
    new_metadata = json.loads((tmp_path / 'new/kernel-metadata.json').read_text())
    _, old_text, _, old_values, old_hashes = clone.read_setup(original)
    _, new_text, _, new_values, new_hashes = clone.read_setup(new)
    assert new_text == old_text.replace('RUN_TAG = "old"', "RUN_TAG = 'resume-2026'").replace(
        'RESUME_MOUNT = None', "RESUME_MOUNT = '/kaggle/input/exploratory-teacher/teacher-old-shard-1-of-2/dataset'")
    assert old_hashes == new_hashes == report['embedded_sha256']
    old_values.update(RUN_TAG=new_values['RUN_TAG'], RESUME_MOUNT=new_values['RESUME_MOUNT'])
    assert old_values == new_values
    assert original['cells'][0] == new['cells'][0]
    new_run = ''.join(new['cells'][2]['source']) if isinstance(new['cells'][2]['source'], list) else new['cells'][2]['source']
    assert 'restore_shard(RESUME_MOUNT' in new_run and 'poll_status' in new_run and 'tqdm' in new_run
    assert re.sub(r'[^a-z0-9]+', '-', new_metadata['title'].lower()).strip('-') == new_metadata['id'].split('/')[1]
    assert new_metadata['kernel_sources'] == ['owner/exploratory-teacher']
    assert 'id_no' not in new_metadata
    expected_metadata = copy.deepcopy(metadata)
    expected_metadata.pop('id_no')
    expected_metadata.update(id=new_metadata['id'], title=new_metadata['title'], kernel_sources=new_metadata['kernel_sources'])
    assert new_metadata == expected_metadata
    assert (tmp_path / 'preserved/original.ipynb').read_bytes() == (source / 'original.ipynb').read_bytes()
    assert (tmp_path / 'preserved/kernel-metadata.json').read_bytes() == (source / 'kernel-metadata.json').read_bytes()
    assert (tmp_path / 'preserved/original-output/teacher-old-shard-1-of-2/dataset/partial.json').read_bytes() == b'{"progress":49}\n'
    assert len(report['original_output_sha256']) == 2
    namespace = {}
    exec(new_text, namespace)
    for name, data in namespace['FILES'].items():
        assert hashlib.sha256(base64.b64decode(data['data'], validate=True)).hexdigest() == data['sha256']
    assert namespace['RUN_TAG'] == 'resume-2026' and namespace['SHARD_INDEX'] == 1
    assert 'credentials' not in json.dumps(new_metadata).lower()


@pytest.mark.parametrize('change', [
    {'run_tag': 'old'}, {'run_tag': 'Bad/secret'}, {'resume_mount': '/tmp/not-input'},
    {'resume_mount': '/kaggle/input/../secret'}, {'kernel_source': 'other/teacher'},
])
def test_invalid_arguments_fail_before_output(tmp_path, change):
    source, output, _, _ = fixture(tmp_path)
    with pytest.raises(ValueError):
        run(tmp_path, source, output, **change)
    assert not (tmp_path / 'new').exists()


def test_tampered_embedded_hash_and_outputs_are_rejected(tmp_path):
    source, output, notebook, _ = fixture(tmp_path)
    notebook['cells'][1]['source'] = notebook['cells'][1]['source'].replace('MODE = "joint"', 'MODE = "joint"\nFILES = {}')
    (source / 'original.ipynb').write_text(json.dumps(notebook))
    with pytest.raises(ValueError, match='duplicate'):
        run(tmp_path, source, output)
    notebook['cells'][1]['source'] = notebook['cells'][1]['source'].replace('\nFILES = {}', '')
    notebook['cells'][1]['outputs'] = [{'output_type': 'stream', 'name': 'stdout', 'text': 'secret'}]
    (source / 'original.ipynb').write_text(json.dumps(notebook))
    with pytest.raises(ValueError, match='outputs'):
        run(tmp_path, source, output)


def test_existing_destination_and_secret_metadata_are_rejected(tmp_path):
    source, output, _, metadata = fixture(tmp_path)
    metadata['api_token'] = 'should-not-be-copied'
    (source / 'kernel-metadata.json').write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match='sensitive'):
        run(tmp_path, source, output)
    assert not (tmp_path / 'new').exists()
    metadata.pop('api_token')
    (source / 'kernel-metadata.json').write_text(json.dumps(metadata))
    (tmp_path / 'new').mkdir()
    with pytest.raises(FileExistsError):
        run(tmp_path, source, output)


def test_original_runner_restores_and_archives_on_setup_failure(tmp_path, monkeypatch):
    source = Path('/tmp/riml-teacher-observed')
    if not (source / 'kernel-metadata.json').exists():
        pytest.skip('original pulled notebook not available')
    output = tmp_path / 'original-output'
    output.mkdir()
    (output / 'partial.json').write_bytes(b'partial evidence')
    clone.clone(source, tmp_path / 'new', tmp_path / 'preserved', run_tag='resume-test',
                resume_mount='/kaggle/input/prior/teacher-bounded2-shard-1-of-2/dataset',
                kernel_source='alinikkhah2001/exploratory-reno-teacher-shard-1-of-2', original_output=output)
    notebook = json.loads((tmp_path / 'new/exploratory-reno-teacher-shard-1-of-2.ipynb').read_bytes())
    setup, runner = (clone.source_text(c) for c in notebook['cells'][1:3])
    calls = []
    stub = types.ModuleType('real_teacher_dataset')
    stub.restore_shard = lambda *args, **kwargs: calls.append((args, kwargs)) or 1
    monkeypatch.setitem(sys.modules, 'real_teacher_dataset', stub)
    kaggle_working = tmp_path / 'working'
    kaggle_working.mkdir()
    real_path = Path
    def redirected(*args, **kwargs):
        if args and args[0] == '/kaggle/working':
            args = (str(kaggle_working), *args[1:])
        return real_path(*args, **kwargs)
    actual_import = builtins.__import__
    def controlled_import(name, *args, **kwargs):
        if name == 'pathlib':
            return types.SimpleNamespace(Path=redirected)
        return actual_import(name, *args, **kwargs)
    def fail_process(*args, **kwargs):
        raise RuntimeError('synthetic staging failure')
    monkeypatch.setattr(subprocess, 'Popen', fail_process)
    namespace = {'__builtins__': {**vars(builtins), '__import__': controlled_import}}
    exec(setup, namespace)
    with pytest.raises(RuntimeError, match='synthetic staging failure'):
        exec(runner, namespace)
    assert calls[0][0][0] == '/kaggle/input/prior/teacher-bounded2-shard-1-of-2/dataset'
    assert calls[0][1] == {'shard_index': 1, 'shard_count': 2, 'splits': ['train', 'validation']}
    assert (kaggle_working / 'teacher-resume-test-shard-1-of-2.zip').is_file()
    assert (kaggle_working / 'teacher-resume-test-shard-1-of-2/notebook-traceback.txt').is_file()


def test_actual_pulled_original_if_available(tmp_path):
    source = Path('/tmp/riml-teacher-observed')
    if not (source / 'kernel-metadata.json').exists():
        pytest.skip('original pulled notebook not available')
    output = tmp_path / 'original-output'
    output.mkdir()
    (output / 'partial.json').write_text('{"synthetic":true}')
    report = clone.clone(source, tmp_path / 'new', tmp_path / 'preserved', run_tag='resume-test',
                         resume_mount='/kaggle/input/prior/teacher-bounded2-shard-1-of-2/dataset',
                         kernel_source='alinikkhah2001/exploratory-reno-teacher-shard-1-of-2', original_output=output)
    before = json.loads((source / 'exploratory-reno-teacher-shard-1-of-2.ipynb').read_bytes())
    after = json.loads((tmp_path / 'new/exploratory-reno-teacher-shard-1-of-2.ipynb').read_bytes())
    _, _, _, old_values, old_hashes = clone.read_setup(before)
    _, _, _, new_values, new_hashes = clone.read_setup(after)
    assert old_hashes == new_hashes == report['embedded_sha256']
    assert old_values['MODE'] == new_values['MODE'] == 'joint'
    assert old_values['SPLITS'] == new_values['SPLITS'] == ['train', 'validation']
    assert old_values['SHARD_INDEX'] == new_values['SHARD_INDEX'] == 1
    assert old_values['SHARD_COUNT'] == new_values['SHARD_COUNT'] == 2
    assert before['cells'][2] == after['cells'][2]
