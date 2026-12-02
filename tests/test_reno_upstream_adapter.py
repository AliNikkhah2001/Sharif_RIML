"""Adapter contract tests use CPU-only test doubles, not upstream models."""
from pathlib import Path
import sys
import types

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import reno_upstream_adapter as adapter
from reno_teacher import REWARD_WEIGHTS


def source_object(root, relative, class_name, init=None):
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("# test double only\n")
    module_name = f"fake_{class_name}"
    module = types.ModuleType(module_name)
    module.__file__ = str(path)
    sys.modules[module_name] = module
    exec(compile(f"class {class_name}:\n    def __call__(self, image, prompt):\n        return image.sum()\n", str(path), "exec"), module.__dict__)
    obj = getattr(module, class_name)()
    if init:
        obj.name, obj.weighting = init
    return obj


def setup_doubles(root):
    pipeline = source_object(root, "models/RewardStableDiffusion.py", "RewardStableDiffusion")
    files = {"HPS": ("rewards/hps.py", "HPSLoss"), "ImageReward": ("rewards/imagereward.py", "ImageRewardLoss"),
             "CLIP": ("rewards/clip.py", "CLIPLoss"), "PickScore": ("rewards/pickscore.py", "PickScoreLoss")}
    scores = [source_object(root, *files[name], (name, weight)) for name, weight in REWARD_WEIGHTS]
    for scorer, (name, _) in zip(scores, REWARD_WEIGHTS):
        model = torch.nn.Sequential(torch.nn.Linear(2, 2), torch.nn.Linear(2, 1))
        model.requires_grad_(False)
        setattr(scorer, adapter._SCORE_MODELS[name], model)
    scores[1].imagereward_model.device = "cuda:0"
    for attr in adapter._PIPELINE_MODELS:
        setattr(pipeline, attr, torch.nn.Linear(2, 2))
    pipeline._execution_device = torch.device("cuda:0")
    path = root / "rewards/utils.py"
    path.write_text("# test double only\n")
    ns = {}
    exec(compile("def clip_img_transform(n):\n    return lambda x: x\n", str(path), "exec"), ns)
    return pipeline, ns["clip_img_transform"], scores


@pytest.fixture
def doubles(monkeypatch, tmp_path):
    monkeypatch.setattr(adapter, "verify_upstream_checkout", lambda path: None)
    return tmp_path, *setup_doubles(tmp_path)


def test_bind_checks_classes_order_weights_and_cuda(doubles):
    root, pipe, preprocess, scorers = doubles
    generate, transform, bound = adapter.bind_upstream(root, pipe, preprocess, scorers, seed=123)
    assert list(bound) == [name for name, _ in REWARD_WEIGHTS]
    x = torch.ones(1, 2)
    assert transform(x) is x
    with pytest.raises(ValueError, match="requires CUDA"):
        generate(x, "p")
    scorers[2].weighting = 0.01
    with pytest.raises(ValueError, match="weight"):
        adapter.bind_upstream(root, pipe, preprocess, scorers, seed=123)
    scorers[2].weighting = 1.0
    with pytest.raises(ValueError, match="preprocess"):
        adapter.bind_upstream(root, pipe, lambda x: x, scorers, seed=123)
    with pytest.raises(ValueError, match="class"):
        adapter.bind_upstream(root, object(), preprocess, scorers, seed=123)


@pytest.mark.parametrize("index", range(4))
@pytest.mark.parametrize("failure", ["trainable", "stale", "missing", "empty"])
def test_scorers_fail_closed_at_bind(doubles, index, failure):
    root, pipe, preprocess, scorers = doubles
    name = REWARD_WEIGHTS[index][0]
    attr = adapter._SCORE_MODELS[name]
    model = getattr(scorers[index], attr)
    param = list(model.parameters())[-1]
    if failure == "trainable":
        param.requires_grad_(True)
    elif failure == "stale":
        param.grad = torch.ones_like(param)
    elif failure == "missing":
        delattr(scorers[index], attr)
    else:
        setattr(scorers[index], attr, torch.nn.Identity())
    with pytest.raises(ValueError, match=name):
        adapter.bind_upstream(root, pipe, preprocess, scorers, seed=123)


def test_scorers_rechecked_after_binding_and_before_each_call(doubles):
    root, pipe, preprocess, scorers = doubles
    generate, _, bound = adapter.bind_upstream(root, pipe, preprocess, scorers, seed=123)
    param = next(scorers[0].hps_model.parameters())
    param.requires_grad_(True)
    with pytest.raises(ValueError, match="HPS.*frozen"):
        generate(torch.ones(1, 2), "p")
    with pytest.raises(ValueError, match="HPS.*frozen"):
        bound["CLIP"](torch.ones(1, 2), "p")
    param.requires_grad_(False)
    param.grad = torch.ones_like(param)
    with pytest.raises(ValueError, match="HPS.*stale"):
        bound["HPS"](torch.ones(1, 2), "p")


class DeviceModel(torch.nn.Module):
    """Device metadata stand-in; no CUDA tensors or CUDA calls are made."""
    def __init__(self, device="cuda:1", buffer_device=None):
        super().__init__()
        self.param = types.SimpleNamespace(device=torch.device(device), requires_grad=False, grad=None)
        self.buf = types.SimpleNamespace(device=torch.device(buffer_device or device))

    def parameters(self, recurse=True):
        return iter((self.param,))

    def buffers(self, recurse=True):
        return iter((self.buf,))


def device_doubles(doubles, monkeypatch):
    root, pipe, preprocess, scorers = doubles
    for attr in adapter._PIPELINE_MODELS:
        setattr(pipe, attr, DeviceModel())
    pipe._execution_device = "cuda:1"
    for scorer, (name, _) in zip(scorers, REWARD_WEIGHTS):
        setattr(scorer, adapter._SCORE_MODELS[name], DeviceModel())
    scorers[1].imagereward_model.device = "cuda"
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 1)
    bound = dict(zip((name for name, _ in REWARD_WEIGHTS), scorers))
    return root, pipe, preprocess, scorers, bound


def test_device_checks_follow_current_device_and_retained_device(doubles, monkeypatch):
    _, pipe, _, scorers, bound = device_doubles(doubles, monkeypatch)
    adapter._check_devices(torch.device("cuda:1"), pipe, bound)
    with pytest.raises(ValueError, match="current CUDA"):
        adapter._check_devices(torch.device("cuda:0"), pipe, bound)
    scorers[1].imagereward_model.device = "cuda:0"
    with pytest.raises(ValueError, match="ImageReward retained.*match"):
        adapter._check_devices(torch.device("cuda:1"), pipe, bound)
    scorers[1].imagereward_model.device = "cpu"
    with pytest.raises(ValueError, match="ImageReward retained.*CUDA"):
        adapter._check_devices(torch.device("cuda:1"), pipe, bound)
    del scorers[1].imagereward_model.device
    with pytest.raises(ValueError, match="ImageReward retained.*unverified"):
        adapter._check_devices(torch.device("cuda:1"), pipe, bound)


@pytest.mark.parametrize("target", ["pipeline_execution", "pipeline_param", "pipeline_buffer", "scorer_param", "scorer_buffer", "pipeline_missing"])
def test_device_mismatches_and_missing_components_fail_closed(doubles, monkeypatch, target):
    _, pipe, _, scorers, bound = device_doubles(doubles, monkeypatch)
    if target == "pipeline_execution":
        pipe._execution_device = "cuda:0"
    elif target == "pipeline_param":
        pipe.unet.param.device = torch.device("cpu")
    elif target == "pipeline_buffer":
        pipe.vae.buf.device = torch.device("cuda:0")
    elif target == "scorer_param":
        scorers[0].hps_model.param.device = torch.device("cuda:0")
    elif target == "scorer_buffer":
        scorers[2].clip_model.buf.device = torch.device("cpu")
    else:
        del pipe.text_encoder
    with pytest.raises(ValueError):
        adapter._check_devices(torch.device("cuda:1"), pipe, bound)


def test_generate_rechecks_runtime_device_before_invocation(doubles, monkeypatch):
    root, pipe, preprocess, scorers, _ = device_doubles(doubles, monkeypatch)
    pipe.apply = lambda **kwargs: kwargs
    monkeypatch.setattr(torch, "Generator", lambda device: types.SimpleNamespace(
        manual_seed=lambda seed: (device, seed)))
    generate, _, _ = adapter.bind_upstream(root, pipe, preprocess, scorers, seed=123)
    fake_latent = types.SimpleNamespace(device=torch.device("cuda:1"))
    result = generate(fake_latent, "p")
    assert result["latents"] is fake_latent
    assert result["generator"] == (torch.device("cuda:1"), 123)
    pipe.unet.param.device = torch.device("cuda:0")
    with pytest.raises(ValueError, match="pipeline unet"):
        generate(fake_latent, "p")


def test_cuda_and_execution_device_unavailable_fail_closed(doubles, monkeypatch):
    _, pipe, _, _, bound = device_doubles(doubles, monkeypatch)
    def unavailable():
        raise RuntimeError("no driver")
    monkeypatch.setattr(torch.cuda, "current_device", unavailable)
    with pytest.raises(ValueError, match="current CUDA device is unverified"):
        adapter._check_devices(torch.device("cuda:1"), pipe, bound)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 1)
    del pipe._execution_device
    with pytest.raises(ValueError, match="pipeline execution device is unverified"):
        adapter._check_devices(torch.device("cuda:1"), pipe, bound)


def test_score_wrapper_rechecks_runtime_device_before_invocation(doubles, monkeypatch):
    root, pipe, preprocess, scorers, _ = device_doubles(doubles, monkeypatch)
    _, _, bound = adapter.bind_upstream(root, pipe, preprocess, scorers, seed=123)
    fake_image = types.SimpleNamespace(device=torch.device("cuda:1"), sum=lambda: 42)
    assert bound["HPS"](fake_image, "p") == 42
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    with pytest.raises(ValueError, match="current CUDA"):
        bound["HPS"](fake_image, "p")
