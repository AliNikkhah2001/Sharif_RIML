"""CPU synthetic plumbing; no real GPU, model, or scientific result."""
import importlib.util
import json
import sys
import types
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file, save_file

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import reno_upstream_control as control
import build_reno_upstream_control as builder


def load_real_trainer(monkeypatch):
    """Execute the pinned trainer itself, with fake optional imports on CPU."""
    checkout = ROOT / 'data/raw/reno-staging/reno'
    if not checkout.exists():
        pytest.skip('pinned checkout not staged')
    control.verify_upstream_checkout(checkout)
    diffusers = types.ModuleType('diffusers')
    class FakeDiffusionPipeline:
        @staticmethod
        def numpy_to_pil(array):
            return [array]
    diffusers.DiffusionPipeline = FakeDiffusionPipeline
    rewards = types.ModuleType('rewards')
    rewards.clip_img_transform = lambda _: (lambda image: image * 0.5 + 0.1)
    base = types.ModuleType('rewards.base_reward')
    base.BaseRewardLoss = object
    monkeypatch.setitem(sys.modules, 'diffusers', diffusers)
    monkeypatch.setitem(sys.modules, 'rewards', rewards)
    monkeypatch.setitem(sys.modules, 'rewards.base_reward', base)
    spec = importlib.util.spec_from_file_location('controlled_trainer_test', checkout / 'training/trainer.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    class TorchProxy:
        def __getattr__(self, name):
            return getattr(torch, name)
        def Generator(self, device='cpu'):
            return torch.Generator(device='cpu' if device == 'cuda' else device)
    module.torch = TorchProxy()
    return module.LatentNoiseTrainer, rewards.clip_img_transform(224)


def fixtures():
    z = torch.tensor([[[[1.0, 2.0], [3.0, 4.0]]]])
    def generate(value, prompt):
        assert prompt == 'synthetic'
        return value.sigmoid()
    scores = {name: (lambda image, prompt, n=i: ((image + n / 10) ** 2).mean())
              for i, (name, _) in enumerate(control.REWARD_WEIGHTS)}
    return z, generate, scores


def test_real_trainer_vs_adapter_cpu(monkeypatch, tmp_path):
    trainer, preprocess = load_real_trainer(monkeypatch)
    z, generate, scores = fixtures()
    file = tmp_path / 'latent.safetensors'
    save_file({'latent': z}, str(file))
    saved = load_file(str(file))['latent']
    upstream, ut = control.upstream_trainer_step(saved, 'synthetic', generate, preprocess, scores, trainer)
    adapter, at = control.adapter_step(saved, 'synthetic', generate, preprocess, scores)
    assert upstream == adapter
    assert set(ut) == set(at) == {'image', 'raw_gradient', 'clipped_gradient', 'updated_latent', 'momentum_buffer'}
    for key in ut:
        torch.testing.assert_close(ut[key], at[key], rtol=0, atol=0)
    uc = control.component_gradients(saved, 'synthetic', generate, preprocess, scores, upstream_formula=True)
    ac = control.component_gradients(saved, 'synthetic', generate, preprocess, scores, upstream_formula=False)
    assert len(uc) == 9
    for key in uc:
        torch.testing.assert_close(uc[key], ac[key], rtol=0, atol=0)
    assert control.differences(ut['updated_latent'], at['updated_latent'])['exact']
    _, changed = control.adapter_step(saved, 'synthetic', lambda x, p: generate(x, p) * 0.9, preprocess, scores)
    assert not control.differences(ut['raw_gradient'], changed['raw_gradient'])['exact']


def test_builder_produces_unexecuted_notebook(tmp_path):
    builder.build(tmp_path)
    notebook = json.loads((tmp_path / 'reno_upstream_control.ipynb').read_text())
    metadata = json.loads((tmp_path / 'kernel-metadata.json').read_text())
    assert all(cell.get('execution_count') is None and cell.get('outputs', []) == [] for cell in notebook['cells'])
    assert metadata['enable_gpu'] and metadata['enable_internet']
    assert metadata['code_file'] == 'reno_upstream_control.ipynb'
    assert 'CONTROL_SHA256' in ''.join(notebook['cells'][1]['source'])
    compile(''.join(notebook['cells'][2]['source']), 'notebook', 'exec')


def test_zero_gradient_comparison_and_shape_check():
    zero = torch.zeros(2)
    assert control.differences(zero, zero)['relative_l2'] is None
    with pytest.raises(ValueError, match='incompatible'):
        control.differences(zero, torch.zeros(3))
