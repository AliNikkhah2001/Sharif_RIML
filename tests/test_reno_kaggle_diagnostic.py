"""CPU plumbing only: these tests do not validate model loading or GPU behavior."""
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import reno_kaggle_diagnostic as diagnostic


def test_replacement_recognizes_pinned_class_name_without_checkout():
    broken = type('MemSaveDropout', (torch.nn.Dropout,), {
        '__module__': 'memsave_torch.nn.Dropout',
        'forward': lambda self, x: torch.dropout(x, self.p, self.train),
    })
    model = torch.nn.Sequential(broken(p=0.4)).eval()
    with pytest.raises(TypeError, match='bool'):
        model(torch.ones(2))
    assert diagnostic._replace_broken_memsave_dropout(model) == 1
    x = torch.ones(2, requires_grad=True)
    model(x).sum().backward()
    assert torch.equal(x.grad, torch.ones_like(x))


def test_memsave_dropout_replacement_preserves_eval_and_gradients(monkeypatch):
    # Exercise the actual pinned class rather than an invented class name.
    staged = Path(__file__).resolve().parents[1] / 'data/raw/reno-staging/memsave_source'
    if not staged.is_dir():
        pytest.skip('pinned memsave checkout is not staged locally')
    monkeypatch.syspath_prepend(str(staged))
    from memsave_torch.nn.Dropout import MemSaveDropout
    broken = MemSaveDropout(0.5).eval()
    with pytest.raises(TypeError, match='bool'):
        broken(torch.ones(3))
    model = torch.nn.Sequential(torch.nn.Sequential(broken), torch.nn.Dropout(0.1)).eval()
    model.alias = broken
    assert diagnostic._replace_broken_memsave_dropout(model) == 1
    assert type(model[0][0]) is torch.nn.Dropout
    assert model.alias is model[0][0]
    assert model[0][0].p == 0.5 and not model[0][0].training
    x = torch.ones(3, requires_grad=True)
    model(x).sum().backward()
    assert torch.equal(x.grad, torch.ones_like(x))
    assert diagnostic._replace_broken_memsave_dropout(model) == 0
    with pytest.raises(ValueError, match='root'):
        diagnostic._replace_broken_memsave_dropout(MemSaveDropout())


def test_replacement_preserves_train_state(monkeypatch):
    staged = Path(__file__).resolve().parents[1] / 'data/raw/reno-staging/memsave_source'
    if not staged.is_dir():
        pytest.skip('pinned memsave checkout is not staged locally')
    monkeypatch.syspath_prepend(str(staged))
    from memsave_torch.nn.Dropout import MemSaveDropout
    model = torch.nn.Sequential(MemSaveDropout(0.0).train())
    assert diagnostic._replace_broken_memsave_dropout(model) == 1
    assert model[0].training and model[0].p == 0.0
    x = torch.ones(3, requires_grad=True)
    model(x).sum().backward()
    assert torch.equal(x.grad, torch.ones_like(x))


@pytest.mark.parametrize('train_input,train_weight,dtype', [
    (True, False, torch.float16), (False, True, torch.float16),
    (True, True, torch.float32), (True, False, torch.float32),
])
def test_pinned_memsave_conv_backward_matches_torch(monkeypatch, train_input, train_weight, dtype):
    staged = Path(__file__).resolve().parents[1] / 'data/raw/reno-staging/memsave_source'
    if not staged.is_dir():
        pytest.skip('pinned memsave checkout is not staged locally')
    monkeypatch.syspath_prepend(str(staged))
    from memsave_torch.nn.functional.Conv import _MemSaveConv, convMemSave
    diagnostic._patch_memsave_conv_backward(_MemSaveConv)
    torch.manual_seed(9)
    x = torch.randn(1, 2, 5, 5, dtype=dtype, requires_grad=train_input)
    w = torch.randn(3, 2, 3, 3, dtype=dtype, requires_grad=train_weight)
    bias = torch.randn(3, dtype=dtype, requires_grad=True)
    reference_x = x.detach().clone().requires_grad_(train_input)
    reference_w = w.detach().clone().requires_grad_(train_weight)
    reference_bias = bias.detach().clone().requires_grad_(True)
    actual = convMemSave(x, w, bias, (1, 1), (1, 1), (1, 1), 1, False, (0, 0))
    expected = torch.nn.functional.conv2d(reference_x, reference_w, reference_bias, padding=1)
    actual.sum().backward()
    expected.sum().backward()
    torch.testing.assert_close(actual, expected)
    for a, b in ((x.grad, reference_x.grad), (w.grad, reference_w.grad),
                 (bias.grad, reference_bias.grad)):
        if a is None:
            assert b is None
        else:
            torch.testing.assert_close(a, b)


def test_fixed_revisions_and_rights_gate(tmp_path):
    config = tmp_path / 'manifest.json'
    config.write_text(json.dumps({'rights_reviewed_for_exact_use': False}))
    with pytest.raises(RuntimeError, match='rights'):
        diagnostic.run(config, tmp_path / 'out', 'joint')
    assert not (tmp_path / 'out').exists()
    with pytest.raises(ValueError, match='mode'):
        diagnostic.run(config, tmp_path / 'out', 'not-a-mode')
    with pytest.raises(ValueError, match='revisions'):
        diagnostic.load_objects('unused', {}, {}, {})


def test_pickle_loading_never_falls_back(monkeypatch):
    seen = []
    def fail(path, **kwargs):
        seen.append(kwargs)
        raise RuntimeError('incompatible safe checkpoint')
    monkeypatch.setattr(torch, 'load', fail)
    with pytest.raises(RuntimeError, match='incompatible'):
        diagnostic._safe_load('input.pt')
    assert seen == [{'map_location': 'cpu', 'weights_only': True}]


def test_hps_bpe_must_be_present_and_identical(tmp_path, monkeypatch):
    package = tmp_path / 'hpsv2'
    target = package / 'src/open_clip/bpe_simple_vocab_16e6.txt.gz'
    target.parent.mkdir(parents=True)
    staged = tmp_path / 'staged.gz'
    staged.write_bytes(b'known data')
    monkeypatch.setattr('importlib.util.find_spec', lambda _: SimpleNamespace(submodule_search_locations=[str(package)]))
    monkeypatch.delitem(sys.modules, 'hpsv2', raising=False)
    with pytest.raises(RuntimeError, match='BPE'):
        diagnostic._prepare_hps_bpe(staged)
    target.write_bytes(b'wrong')
    with pytest.raises(RuntimeError, match='BPE'):
        diagnostic._prepare_hps_bpe(staged)
    target.write_bytes(staged.read_bytes())
    diagnostic._prepare_hps_bpe(staged)
    monkeypatch.setitem(sys.modules, 'hpsv2', object())
    with pytest.raises(RuntimeError, match='imported'):
        diagnostic._prepare_hps_bpe(staged)


def test_notebook_is_unexecuted_and_references_real_runner():
    path = Path(__file__).resolve().parents[1] / 'notebooks/kaggle_reno_gpu_diagnostic.ipynb'
    notebook = json.loads(path.read_text())
    code = [cell for cell in notebook['cells'] if cell['cell_type'] == 'code']
    assert all(cell['execution_count'] is None and not cell['outputs'] for cell in code)
    assert any('from reno_kaggle_diagnostic import run' in ''.join(cell['source']) for cell in code)


def test_cuda_failure_preserves_original_exception_and_phase(tmp_path, monkeypatch):
    config = tmp_path / 'manifest.json'
    config.write_text(json.dumps({'rights_reviewed_for_exact_use': True}))
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    out = tmp_path / 'diagnostic'
    with pytest.raises(RuntimeError, match='CUDA required'):
        diagnostic.run(config, out, 'joint')
    report = json.loads((out / 'report.json').read_text())
    assert report['status'] == 'failed'
    assert report['phase'] == 'hardware_and_environment'
    assert 'CUDA required' in (out / 'traceback.txt').read_text()
