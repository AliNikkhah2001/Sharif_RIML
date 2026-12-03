"""Explicit-stream tensor training and trusted local checkpointing for mappers.

Data are (initial latent, frozen prompt embedding, teacher optimized latent).
Split prompts before constructing these tensors. This module cannot establish
prompt disjointness, text-encoder provenance, or teacher correctness.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
from importlib import metadata as importlib_metadata
import math
import os
import tempfile
from numbers import Real
import platform
from pathlib import Path

import torch

if __package__:
    from .production_mappers import MapperConfig, create_mapper
else:
    from production_mappers import MapperConfig, create_mapper


@dataclass(frozen=True)
class TrainingConfig:
    batch_size: int = 8
    learning_rate: float = 0.001
    weight_decay: float = 0.0
    seed: int = 42

    def __post_init__(self):
        if type(self.batch_size) is not int or self.batch_size < 1:
            raise ValueError("batch_size must be a positive integer")
        # Two derived seeds use seed+1 and seed+2; avoid signed-64 overflow.
        if type(self.seed) is not int or not 0 <= self.seed <= 2**63 - 3:
            raise ValueError("seed must be an integer between 0 and 2**63 - 3")
        for name, value in (("learning_rate", self.learning_rate), ("weight_decay", self.weight_decay)):
            if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
                raise ValueError(f"{name} must be finite and numeric")
        if self.learning_rate <= 0 or self.weight_decay < 0:
            raise ValueError("invalid optimizer configuration")


def _fingerprint(data):
    digest = hashlib.sha256()
    for tensor in data:
        x = tensor.detach().cpu().contiguous()
        digest.update(str((tuple(x.shape), x.dtype)).encode())
        # View as bytes so bfloat16 is supported without numpy dtype conversion.
        digest.update(x.view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def _check_data(data, config):
    if len(data) != (5 if config.routing_blocks else 3):
        raise ValueError("data must contain z, text, target and, for routing, tokens and mask")
    z, text, target = data[:3]
    if any(x.device.type != "cpu" for x in data):
        raise ValueError("training dataset tensors must reside on CPU")
    if z.ndim != 4 or z.shape[0] < 1 or z.shape[1] != config.channels or min(z.shape) < 1:
        raise ValueError("invalid initial latents")
    if text.shape != (z.shape[0], config.text_dim) or target.shape != z.shape:
        raise ValueError("invalid text or target shape")
    if any(not x.is_floating_point() or x.dtype != z.dtype for x in data[:3]):
        raise ValueError("latent, text and target must share floating dtype")
    if any(not torch.isfinite(x).all() for x in data):
        raise ValueError("dataset must be finite")
    if config.routing_blocks:
        tokens, mask = data[3:]
        if tokens.ndim != 3 or tokens.shape[0] != len(z) or tokens.shape[1] < 1 or tokens.shape[2] != config.token_dim or tokens.dtype != z.dtype:
            raise ValueError("invalid token states")
        if mask.dtype != torch.bool or mask.shape != tokens.shape[:2] or not mask.any(dim=1).all():
            raise ValueError("invalid token mask")
    if z.dtype != torch.float32:
        raise ValueError("trainer currently supports float32 datasets only")


def runtime_metadata(device):
    """Record selected nonsecret execution facts and hashes of the local trainer.

    A source hash identifies bytes, not the completeness or authenticity of a
    code bundle. No environment variables, paths, or machine names are captured.
    """
    device = torch.device(device)
    versions = {}
    for distribution in ("torch", "numpy", "safetensors", "tensorboard"):
        try:
            versions[distribution] = importlib_metadata.version(distribution)
        except importlib_metadata.PackageNotFoundError:
            versions[distribution] = None
    sources = {}
    for name in ("mapper_training.py", "production_mappers.py", "token_routing.py"):
        path = Path(__file__).with_name(name)
        if path.is_file():
            sources[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    gpu = device.type == "cuda"
    return {
        "runtime_library_versions": versions,
        "python_implementation": platform.python_implementation(),
        "python_version": platform.python_version(),
        "platform_system": platform.system(),
        "platform_release": platform.release(),
        "machine": platform.machine(),
        "device": str(device),
        "cuda_runtime": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "gpu_name": torch.cuda.get_device_name(device) if gpu else None,
        "gpu_total_bytes": torch.cuda.get_device_properties(device).total_memory if gpu else None,
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "source_sha256": sources,
    }


class MapperTrainer:
    """Reproducible single-process training, resumable at batch boundaries.

    Owns separate CPU shuffle and model-device loss RNGs. Determinism across
    PyTorch releases, hardware, and nondeterministic GPU kernels is not promised.
    Provide immutable training tensors throughout a run.
    """
    def __init__(self, model_config: MapperConfig, train_config: TrainingConfig, data,
                 *, device="cpu", revision="unknown", provenance=None):
        _check_data(data, model_config)
        self.data = tuple(x.detach().clone() for x in data)
        self.data_hash = _fingerprint(self.data)
        self.train_config = train_config
        self.device = torch.device(device)
        self.model = create_mapper(model_config, train_config.seed).to(self.device)
        delta = self.data[2].double() - self.data[0].double()
        std = float(delta.std(unbiased=False))
        self.model.set_normalization(float(delta.mean()), max(std, 1e-6))
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=train_config.learning_rate,
                                           weight_decay=train_config.weight_decay)
        self.shuffle_rng = torch.Generator(device="cpu").manual_seed(train_config.seed + 1)
        # MPS generators are unreliable across PyTorch versions; keep loss RNG on CPU and move noise.
        loss_device = "cpu" if self.device.type == "mps" else self.device
        self.loss_rng = torch.Generator(device=loss_device).manual_seed(train_config.seed + 2)
        self.permutation = None
        self.cursor = 0
        self.epoch = 0
        self.step = 0
        self.metadata = {"revision": revision, "provenance": provenance or {},
                         "torch_version": str(torch.__version__), "python": platform.python_version(),
                         "device": str(self.device), "runtime": runtime_metadata(self.device),
                         "seeds": {"model": train_config.seed, "shuffle": train_config.seed + 1,
                                   "loss": train_config.seed + 2}}

    def train_step(self):
        self.model.train()
        if self.permutation is None:
            self.permutation = torch.randperm(len(self.data[0]), generator=self.shuffle_rng)
            self.cursor = 0
        indices = self.permutation[self.cursor:self.cursor + self.train_config.batch_size]
        batch = [x[indices].to(self.device) for x in self.data]
        z, text, target = batch[:3]
        conditioning = {'tokens': batch[3], 'mask': batch[4]} if len(batch) == 5 else {}
        self.optimizer.zero_grad(set_to_none=True)
        loss, metrics = self.model.loss(z, text, target, generator=self.loss_rng, step=self.step, **conditioning)
        if not torch.isfinite(loss):
            raise FloatingPointError("nonfinite training loss")
        loss.backward()
        if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in self.model.parameters()):
            raise FloatingPointError("nonfinite gradient")
        self.optimizer.step()
        self.step += 1
        self.cursor += len(indices)
        if self.cursor == len(self.data[0]):
            self.epoch += 1
            self.cursor = 0
            self.permutation = None
        return {"loss": float(loss.detach()), **{k: float(v) for k, v in metrics.items()}}

    @torch.no_grad()
    def evaluate_mse(self, data, *, seed=1234, sample_steps=4, prior_mean=True):
        """Original-unit correction MSE, one fixed stochastic draw per example."""
        _check_data(data, self.model.config)
        self.model.eval()
        # Keep eval RNG on CPU when training on MPS (same as loss_rng).
        gen_device = "cpu" if self.device.type == "mps" else self.device
        generator = torch.Generator(device=gen_device).manual_seed(seed)
        total, n = 0.0, 0
        for start in range(0, len(data[0]), self.train_config.batch_size):
            batch = [x[start:start + self.train_config.batch_size].to(self.device) for x in data]
            z, text, target = batch[:3]
            conditioning = {'tokens': batch[3], 'mask': batch[4]} if len(batch) == 5 else {}
            pred = self.model.map(z, text, generator=generator, prior_mean=prior_mean, sample_steps=sample_steps, **conditioning)
            # MPS lacks float64; reduce on CPU so metrics match CUDA float64 audits.
            total += float((pred.detach().cpu().double() - target.detach().cpu().double()).square().sum())
            n += target.numel()
        return total / n

    def save(self, path, *, extra=None):
        """Atomically save at a batch boundary. Only load trusted checkpoints."""
        payload = {"format_version": 1, "model_config": asdict(self.model.config),
                   "training_config": asdict(self.train_config), "model": self.model.state_dict(),
                   "optimizer": self.optimizer.state_dict(), "step": self.step, "epoch": self.epoch,
                   "cursor": self.cursor, "permutation": self.permutation,
                   "shuffle_rng": self.shuffle_rng.get_state(), "loss_rng": self.loss_rng.get_state(),
                   "data_hash": self.data_hash, "metadata": self.metadata, "extra": extra}
        path = Path(path)
        # The previous checkpoint stays valid if serialization is interrupted.
        fd, temporary = tempfile.mkstemp(prefix='.checkpoint-', dir=path.parent)
        try:
            with os.fdopen(fd, 'wb') as stream:
                torch.save(payload, stream)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, path)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)

    @classmethod
    def load(cls, path, data, *, device="cpu"):
        """Resume with identical data/order and same device type as checkpoint."""
        payload = torch.load(Path(path) if isinstance(path, (str, Path)) else path, map_location="cpu", weights_only=True)
        if payload["format_version"] != 1:
            raise ValueError("unsupported checkpoint format")
        if torch.device(payload["metadata"]["device"]).type != torch.device(device).type:
            raise ValueError("resuming on a different device type is not supported")
        obj = cls(MapperConfig(**payload["model_config"]), TrainingConfig(**payload["training_config"]),
                  data, device=device, revision=payload["metadata"]["revision"],
                  provenance=payload["metadata"]["provenance"])
        if obj.data_hash != payload["data_hash"]:
            raise ValueError("training data differ from checkpoint")
        obj.model.load_state_dict(payload["model"])
        obj.optimizer.load_state_dict(payload["optimizer"])
        obj.step, obj.epoch, obj.cursor = payload["step"], payload["epoch"], payload["cursor"]
        obj.permutation = payload["permutation"]
        obj.shuffle_rng.set_state(payload["shuffle_rng"])
        obj.loss_rng.set_state(payload["loss_rng"])
        obj.metadata = payload["metadata"]
        return obj


def load_mapper(path, *, device="cpu"):
    """Restore a model for inference without requiring training data."""
    payload = torch.load(Path(path), map_location="cpu", weights_only=True)
    if payload["format_version"] != 1:
        raise ValueError("unsupported checkpoint format")
    model = create_mapper(MapperConfig(**payload["model_config"])).to(device)
    model.load_state_dict(payload["model"])
    return model.eval()
