"""Adapter for already-loaded objects from the pinned ReNO checkout.

No loader is provided: upstream resolves several model dependencies at floating
revisions, and merely naming a revision does not prove the loaded weights. This
adapter therefore cannot authorize a real run or certify checkpoint provenance.
Use only in a fresh process with a clean, separately verified upstream checkout.
"""
from pathlib import Path
import inspect

import torch

try:
    from .reno_pilot import verify_upstream_checkout
    from .reno_teacher import REWARD_WEIGHTS
except ImportError:
    from reno_pilot import verify_upstream_checkout
    from reno_teacher import REWARD_WEIGHTS


# These are the model attributes used by the pinned reward implementations.
_SCORE_MODELS = {"HPS": "hps_model", "ImageReward": "imagereward_model",
                 "CLIP": "clip_model", "PickScore": "pickscore_model"}
_PIPELINE_MODELS = ("vae", "unet", "text_encoder")


def _module(owner, attr, label):
    model = getattr(owner, attr, None)
    if not isinstance(model, torch.nn.Module):
        raise ValueError(f"{label} {attr} must be an inspectable torch module")
    params = tuple(model.parameters())
    if not params:
        raise ValueError(f"{label} {attr} has no inspectable parameters")
    return model, params


def _check_scorers(bound):
    for name, obj in bound.items():
        _, params = _module(obj, _SCORE_MODELS[name], name)
        for param in params:
            if param.requires_grad:
                raise ValueError(f"{name} scorer parameters must be frozen")
            if param.grad is not None:
                raise ValueError(f"{name} scorer has stale parameter gradients")


def _cuda_device(value, current, label):
    try:
        # An integer device is ambiguous and may query an accelerator on CPU.
        if not isinstance(value, (str, torch.device)):
            raise ValueError
        device = torch.device(value)
    except (TypeError, ValueError, RuntimeError):
        raise ValueError(f"{label} device is unverified") from None
    if device.type != "cuda":
        raise ValueError(f"{label} must be on CUDA")
    return torch.device("cuda", current if device.index is None else device.index)


def _check_module_device(model, params, expected, label):
    for tensor in (*params, *model.buffers()):
        if tensor.device != expected:
            raise ValueError(f"{label} parameters or buffers do not match CUDA device")


def _check_devices(device, pipeline, bound):
    # HPS, CLIP and PickScore explicitly use .to("cuda"), which resolves to
    # the thread's current device, not necessarily CUDA:0 or the latent device.
    if device.type != "cuda":
        raise ValueError("upstream ReNO generator requires CUDA")
    try:
        current = torch.cuda.current_device()
    except Exception as exc:
        raise ValueError("current CUDA device is unverified") from exc
    expected = _cuda_device(device, current, "input")
    if expected.index != current:
        raise ValueError("input differs from current CUDA device used by upstream")
    try:
        execution = pipeline._execution_device
    except (AttributeError, RuntimeError) as exc:
        raise ValueError("pipeline execution device is unverified") from exc
    if _cuda_device(execution, current, "pipeline execution") != expected:
        raise ValueError("pipeline execution device does not match input")
    for attr in _PIPELINE_MODELS:
        model, params = _module(pipeline, attr, "pipeline")
        _check_module_device(model, params, expected, f"pipeline {attr}")
    for name, obj in bound.items():
        model, params = _module(obj, _SCORE_MODELS[name], name)
        _check_module_device(model, params, expected, name)
    ir = getattr(bound["ImageReward"], "imagereward_model")
    retained = getattr(ir, "device", None)
    if _cuda_device(retained, current, "ImageReward retained") != expected:
        raise ValueError("ImageReward retained device does not match input")


def bind_upstream(checkout: str | Path, pipeline, preprocess, reward_objects, *, seed: int):
    """Bind source-origin-checked objects to the generic trajectory interface.

    Check known scorer module parameters at bind and at each generation/scoring
    entry. Runtime checks require the current CUDA device, latent/image, all
    scorer and core pipeline parameters/buffers, pipeline execution device and
    ImageReward's retained device to agree. CPU-offloaded/meta models are not
    supported. This does not inspect arbitrary hooks, unregistered tensors,
    dependencies or mutations during a forward/backward; an isolated immutable
    process and independent preflight remain necessary. Exact model files,
    revisions, dtype, environment, scheduler and physical VRAM are unverified.
    The bindings are not proof of numerical equivalence.
    """
    root = Path(checkout).resolve(strict=True)
    verify_upstream_checkout(root)
    if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    expected_classes = {"HPS": ("rewards/hps.py", "HPSLoss"),
                        "ImageReward": ("rewards/imagereward.py", "ImageRewardLoss"),
                        "CLIP": ("rewards/clip.py", "CLIPLoss"),
                        "PickScore": ("rewards/pickscore.py", "PickScoreLoss")}
    if len(reward_objects) != 4:
        raise ValueError("exactly four reward objects required")

    def verify_object(obj, relative, name):
        cls = type(obj)
        try:
            source = Path(inspect.getfile(cls)).resolve()
        except (TypeError, OSError):
            raise ValueError(f"unexpected upstream class for {name}") from None
        if cls.__name__ != name or source != root / relative:
            raise ValueError(f"unexpected upstream class for {name}")

    verify_object(pipeline, "models/RewardStableDiffusion.py", "RewardStableDiffusion")
    bound = {}
    for obj, (expected_name, weight) in zip(reward_objects, REWARD_WEIGHTS):
        if getattr(obj, "name", None) != expected_name or getattr(obj, "weighting", None) != weight:
            raise ValueError("unexpected reward order, name, or weight")
        relative, cls = expected_classes[expected_name]
        verify_object(obj, relative, cls)
        bound[expected_name] = obj
    # The transform returned by clip_img_transform is a torchvision Compose, so
    # its object origin cannot identify which upstream factory created it. Do not
    # accept an externally supplied transform: call the checked upstream factory.
    if not inspect.isfunction(preprocess) or preprocess.__name__ != "clip_img_transform" or Path(inspect.getfile(preprocess)).resolve() != root / "rewards/utils.py":
        raise ValueError("preprocess must be upstream clip_img_transform factory")
    transform = preprocess(224)
    _check_scorers(bound)

    def generate(latent, prompt):
        _check_scorers(bound)
        _check_devices(latent.device, pipeline, bound)
        generator = torch.Generator(device=latent.device).manual_seed(seed)
        # Pinned trainer uses apply defaults (guidance 1.0). At scale 1 there is
        # no classifier-free guidance; 0.0 from the plan is also unguided but is
        # passed explicitly and must be checked on the real pipeline.
        return pipeline.apply(latents=latent, prompt=prompt, generator=generator,
                              num_inference_steps=1, guidance_scale=0.0,
                              height=512, width=512)
    def wrap_score(name):
        def score(image, prompt):
            _check_scorers(bound)
            _check_devices(image.device, pipeline, bound)
            return bound[name](image, prompt)
        return score

    return generate, transform, {name: wrap_score(name) for name in bound}
