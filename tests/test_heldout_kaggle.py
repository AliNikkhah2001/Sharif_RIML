"""CPU-only synthetic end-to-end plumbing; no scientific results or real models."""
import ast
import hashlib
import importlib.metadata
import json
from pathlib import Path

import nbformat
import pytest
import torch

from src import build_heldout_kaggle as builder, heldout_kaggle_runner as runner
from src import heldout_images as heldout, mapper_sweep
from test_heldout_images import fixture, models, ToyPipe
from test_t2i_blip_vqa_adapter import synthetic_official


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def config(tmp_path):
    data, export, _ = fixture(tmp_path)
    selection = tmp_path / 'selection.json'; selection.write_text('{}')
    inputs = tmp_path / 'inputs.json'; inputs.write_text('{}')
    checkpoint = tmp_path / 'vqa.pth'; checkpoint.write_bytes(b'synthetic')
    bert = tmp_path / 'bert'; bert.mkdir(); (bert / 'vocab.txt').write_text('synthetic')
    source = tmp_path / 'source'; (source / 'BLIPvqa_eval' / 'configs').mkdir(parents=True)
    (source / 'BLIPvqa_eval' / 'configs' / 'vqa.yaml').write_text('vit_grad_ckpt: False')
    return dict(dataset=str(data), export=str(export), selection=str(selection), inputs=str(inputs),
                vqa_source=str(source), vqa_checkpoint=str(checkpoint), bert_dir=str(bert),
                manifest_sha256=digest(data / 'manifest.json'), selection_sha256=digest(selection),
                inputs_sha256=digest(inputs), vqa_checkpoint_sha256=digest(checkpoint),
                bert_sha256=runner.file_inventory(bert), package_versions={name: 'synthetic' for name in (
                    'torch', 'torchvision', 'diffusers', 'transformers', 'safetensors', 'Pillow',
                    'memsave-torch', 'spacy', 'en-core-web-sm', 'timm', 'ruamel.yaml', 'numpy')},
                mapper_seed=1234)


def test_orchestration_generation_and_audited_vqa(tmp_path, monkeypatch):
    old = torch.get_num_threads(); torch.set_num_threads(1)
    try:
        cfg = config(tmp_path)
        monkeypatch.setattr(runner.diagnostic, 'verify_checkout', lambda source: {'synthetic': True})
        monkeypatch.setattr(runner.importlib.metadata, 'version', lambda name: 'synthetic')
        monkeypatch.setattr(heldout.vqa, 'verify_source', lambda source: {'synthetic': True})
        monkeypatch.setattr(runner.diagnostic, '_adapt_source', lambda *args: {'synthetic': True})
        # read_run expects its own fixed source identity; prepare_run writes this identity.
        identity = {'repository': heldout.vqa.REPOSITORY, 'revision': heldout.vqa.REVISION,
                    'verified_files_sha256': dict(heldout.vqa.SOURCE_HASHES), 'full_checkout_verified': False,
                    'model_checkpoint_version': 'unverified', 'spacy_model_version': 'unverified',
                    'model_invocation': 'unverified'}
        monkeypatch.setattr(heldout.vqa, 'verify_source', lambda source: identity)
        def fake_generation(dataset, export, selection, inputs, output, **kwargs):
            _, provenance = mapper_sweep.load_real_export(export)
            _, _, records = heldout.test_records(dataset, provenance)
            generated = heldout.generate(records, models(), ToyPipe(), output,
                                         mapper_seed=kwargs['mapper_seed'], device=torch.device('cpu'))
            heldout.stage_vqa(generated, Path(output) / 'vqa', kwargs['vqa_source'])
            (Path(output) / 'generation.json').write_text(json.dumps({'records': generated}))
        monkeypatch.setattr(heldout, 'run', fake_generation)
        calls = []
        def invoke(command, work, env, log):
            assert command[-2:] == ['--np_num', '8'] and env['HF_HUB_OFFLINE'] == '1'
            out = Path(command[command.index('--out_dir') + 1]); calls.append(out)
            manifest = json.loads((out / 'adapter_manifest.json').read_text())
            count = len(manifest['records'])
            synthetic_official(out, manifest, [['green?'] * count] + [[''] * count for _ in range(7)],
                               [[.5] * count for _ in range(8)])
            log.write(('CHECKPOINT_MISSING_KEYS: [] UNEXPECTED_KEYS: []\n') * 8)
            log.flush()
            return 0
        result = runner.run(cfg, tmp_path / 'output', release_test=True, invoke=invoke)
        assert len(calls) == len(heldout.METHODS)
        assert result['status'] == 'completed_output_audited_compatibility_equivalence_unverified'
        assert all(r['status'] == 'audited' for r in result['runs'])
        for out in calls:
            assert json.loads((out / 'audited_results.json').read_text())['rows'][0]['value'] == .5
    finally:
        torch.set_num_threads(old)


def test_identity_release_and_failed_run_preserved(tmp_path, monkeypatch):
    cfg = config(tmp_path)
    monkeypatch.setattr(runner.diagnostic, 'verify_checkout', lambda source: {'synthetic': True})
    monkeypatch.setattr(runner.importlib.metadata, 'version', lambda name: 'synthetic')
    with pytest.raises(PermissionError):
        runner.run(cfg, tmp_path / 'denied', release_test=False)
    assert not (tmp_path / 'denied').exists()
    Path(cfg['vqa_checkpoint']).write_bytes(b'changed')
    with pytest.raises(ValueError, match='input identity'):
        runner.verify_inputs(cfg)
    Path(cfg['vqa_checkpoint']).write_bytes(b'synthetic')
    (Path(cfg['bert_dir']) / 'extra').write_text('unexpected')
    with pytest.raises(ValueError, match='tokenizer identity'):
        runner.verify_inputs(cfg)
    (Path(cfg['bert_dir']) / 'extra').unlink()
    monkeypatch.setattr(heldout, 'run', lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError('synthetic failure')))
    with pytest.raises(RuntimeError, match='synthetic failure'):
        runner.run(cfg, tmp_path / 'failed', release_test=True)
    state = json.loads((tmp_path / 'failed' / 'orchestration.json').read_text())
    assert state['status'] == 'failed' and state['error'] == 'synthetic failure'


def test_unsubmitted_bundle(tmp_path):
    cfg = config(tmp_path)
    for key in ('dataset', 'export', 'selection', 'inputs', 'vqa_source', 'vqa_checkpoint', 'bert_dir'):
        cfg[key] = '/kaggle/input/dependencies/' + key
    path = tmp_path / 'config.json'; path.write_text(json.dumps(cfg))
    dest = tmp_path / 'notebook'
    builder.build(dest, path, owner='owner', run_tag='trial', dataset_sources=['owner/dependencies'], watchdog_seconds=20,
                  resume_from='/kaggle/input/previous/generated')
    notebook = nbformat.read(dest / 'heldout.ipynb', as_version=4); nbformat.validate(notebook)
    for cell in notebook.cells:
        if cell.cell_type == 'code':
            ast.parse(cell.source)
            assert cell.execution_count is None and cell.outputs == []
    metadata = json.loads((dest / 'kernel-metadata.json').read_text())
    assert metadata['dataset_sources'] == ['owner/dependencies'] and metadata['enable_internet'] is False
    assert '--release-test' in notebook.cells[-1].source and 'killpg' in notebook.cells[-1].source
    assert 'RELEASE_TEST = False' in notebook.cells[1].source
    assert "RESUME_FROM = '/kaggle/input/previous/generated'" in notebook.cells[1].source
    assert "'--resume-from'" in notebook.cells[-1].source
    with pytest.raises(ValueError, match='prior generated directory'):
        builder.build(tmp_path / 'bad', path, owner='owner', run_tag='bad',
                      dataset_sources=['owner/dependencies'], resume_from='/tmp/prior')
    # Execute generated cells on CPU: release gate must fail and preserve evidence.
    scope = {}
    exec(notebook.cells[1].source, scope)
    source = notebook.cells[-1].source.replace("Path('/kaggle/working')", f'Path({str(tmp_path)!r})')
    with pytest.raises(PermissionError, match='validation checkpoint'):
        exec(source, scope)
    root = tmp_path / 'heldout-trial'
    inventory = json.loads((root / 'artifact_inventory.json').read_text())
    assert 'notebook-traceback.txt' in inventory['files']
    assert inventory['files']['notebook-traceback.txt']['sha256'] == digest(root / 'notebook-traceback.txt')
