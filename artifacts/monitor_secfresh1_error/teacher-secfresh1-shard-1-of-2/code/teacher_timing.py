"""Capture new, paired teacher trajectory and final-image timings, never historical estimates.

No model downloads, GPU jobs, or command line entry point.
Measured mode uses synchronized single-device CUDA wall time; synthetic mode is
explicit and injectable for CPU tests. Hashes bind bytes, not truthful execution.
The caller must provide the verified real generator/scorers and render the best
latent with the held-out image-generation convention; this module cannot verify
that arbitrary callables actually use the claimed weights or scheduler.
"""
from __future__ import annotations

import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

try:
    from . import real_teacher_dataset as teacher
    from .reno_teacher import REWARD_WEIGHTS, run_trajectory
except ImportError:
    import real_teacher_dataset as teacher
    from reno_teacher import REWARD_WEIGHTS, run_trajectory

SCHEMA = 'teacher-pair-timing-v1'


def _hash(data):
    return hashlib.sha256(data).hexdigest()


def _bytes(path):
    path = Path(path)
    if path.is_symlink() or not path.is_file():
        raise ValueError('artifact must be a regular non-symlink file')
    return path.read_bytes()


def _duration(start, end):
    value = end - start
    if not math.isfinite(value) or value <= 0:
        raise ValueError('clock must advance by a positive finite duration')
    return value


def _backend(kind, device, clock, sync):
    if kind == 'synthetic':
        if clock is None or sync is None:
            raise ValueError('synthetic timing requires injected clock and sync')
        return clock, sync
    if kind != 'measured' or clock is not None or sync is not None:
        raise ValueError('measured timing must use the real CUDA clock and synchronization')
    device = torch.device(device)
    if device.type != 'cuda' or not torch.cuda.is_available():
        raise RuntimeError('measured timing requires CUDA')
    if device.index is None:
        raise ValueError('explicit CUDA device index required')
    return time.perf_counter, lambda: torch.cuda.synchronize(device)


def measure_model_load(loader, *, kind, device, clock=None, sync=None):
    """Measure loading separately; synchronized pre-load CUDA initialization is excluded.

    Use only around the actual load in the same process. Never amortize or add
    this session-level number to per-pair measurements without a stated policy.
    """
    clock, sync = _backend(kind, device, clock, sync)
    sync()
    start = clock()
    value = loader()
    sync()
    seconds = _duration(start, clock())
    return value, {'schema': 'teacher-model-load-timing-v1', 'kind': kind,
                   'seconds': seconds, 'scope': 'loader call; CUDA context initialization before timer excluded',
                   'device': str(device)}


def capture_pair(*, manifest_path, provenance_path, key, initial_latent, generate,
                 preprocess, rewards, render, persist, evidence_path, kind, device,
                 thermal_state, prior_trajectories, model_load_evidence=None,
                 on_point=None, clock=None, sync=None, synthetic_trajectory=None):
    """Run one trajectory then render its selected latent under one wall timer.

    persist(result, image) runs AFTER timing and returns paths named record,
    initial, teacher, output, image. The record must be made from this result and
    exact provenance via real_teacher_dataset.create_record; the three latent
    files use unbatched float32 .npy and image is a heldout-style PNG. The render
    callable receives (best_latent, prompt), including any device transfer. It
    must perform the real final generation, not return a cached trajectory image.
    on_point overhead, if present, is included, just as in real dataset creation.
    Input noise construction, model loading, prompt embedding, encoding and file
    writes are excluded. No output evidence is created on any failure.
    """
    clock, sync = _backend(kind, device, clock, sync)
    if kind == 'measured' and synthetic_trajectory is not None:
        raise ValueError('trajectory injection is synthetic only')
    trajectory = run_trajectory if synthetic_trajectory is None else synthetic_trajectory
    if thermal_state not in ('cold_first_trajectory', 'warm') or type(prior_trajectories) is not int or prior_trajectories < 0:
        raise ValueError('explicit cold/warm state and prior trajectory count required')
    if (thermal_state == 'cold_first_trajectory') != (prior_trajectories == 0):
        raise ValueError('cold/warm state conflicts with prior trajectories')
    if not isinstance(key, tuple) or len(key) != 2:
        raise ValueError('key must be a (prompt_id, seed) tuple')
    raw_manifest = _bytes(manifest_path)
    manifest = teacher.td._parse(raw_manifest)
    provenance = teacher.td._parse(_bytes(provenance_path))
    rows = teacher.td.expected_records(manifest)
    if key not in rows or provenance.get('manifest_raw_sha256') != _hash(raw_manifest):
        raise ValueError('manifest or pair provenance mismatch')
    settings = provenance.get('settings', {})
    expected_settings = {'reward_weights': dict(REWARD_WEIGHTS), 'points': 50, 'updates': 49,
                         'pipeline_seed': 2718, 'steps': 1, 'guidance_scale': 0.0, 'resolution': 512,
                         'initial_noise': 'CPU torch.randn float32 seeded by manifest uint64; cast CUDA float16'}
    if any(settings.get(k) != v for k, v in expected_settings.items()) or settings.get('mode') not in ('joint', 'sequential'):
        raise ValueError('teacher settings or reward weights mismatch')
    if not isinstance(provenance.get('model_revisions'), dict) or not provenance['model_revisions'] or not isinstance(provenance.get('model_hashes'), dict) or not provenance['model_hashes']:
        raise ValueError('model revisions and weight inventories required')
    if not isinstance(initial_latent, torch.Tensor) or tuple(initial_latent.shape) != (1, 4, 64, 64):
        raise ValueError('initial latent shape mismatch')
    if kind == 'measured' and (initial_latent.device != torch.device(device) or initial_latent.dtype != torch.float16):
        raise ValueError('measured initial latent must be FP16 on the measured CUDA device')
    expected = torch.randn((1, 4, 64, 64), generator=torch.Generator(device='cpu').manual_seed(int(key[1])), dtype=torch.float32).half().float()
    if not torch.equal(initial_latent.detach().cpu().float(), expected):
        raise ValueError('initial noise does not match seed and FP16 convention')
    if Path(evidence_path).exists() or Path(evidence_path).is_symlink():
        raise FileExistsError(evidence_path)
    load_hash = None
    if model_load_evidence is not None:
        load_raw = _bytes(model_load_evidence)
        load = teacher.td._parse(load_raw)
        if load.get('schema') != 'teacher-model-load-timing-v1' or load.get('kind') != kind or load.get('device') != str(device):
            raise ValueError('model load evidence mismatch')
        load_hash = _hash(load_raw)
    row = rows[key]
    sync()
    start = clock()
    result = trajectory(initial_latent, row['prompt'], generate, preprocess, rewards,
                        mode=settings['mode'], on_point=on_point)
    sync()
    after_optimization = clock()
    image = render(result.best_latent, row['prompt'])
    sync()
    end = clock()
    optimization = _duration(start, after_optimization)
    generation = _duration(after_optimization, end)
    total = _duration(start, end)
    # Enforce exact artifact names so the manifest cannot accidentally bind a
    # timing to a different pair, latent or generated PNG.
    paths = persist(result, image)
    if not isinstance(paths, dict) or set(paths) != {'record', 'initial', 'teacher', 'output', 'image'}:
        raise ValueError('persist must return the five artifact paths')
    raw_artifacts = {name: _bytes(path) for name, path in paths.items()}
    tensors, stored = teacher.read_record(paths['record'], manifest, key, provenance)
    if (stored['trace'] != result.trace or stored['updates'] != result.updates or
            stored['best_index'] != result.best_index or
            not torch.equal(tensors['initial_latent'], initial_latent.detach().cpu().float()) or
            not torch.equal(tensors['optimized_latent'], result.best_latent.detach().cpu().float())):
        raise ValueError('persisted record differs from measured trajectory')
    import io
    for name, tensor in [('initial', tensors['initial_latent']), ('teacher', tensors['optimized_latent']), ('output', tensors['optimized_latent'])]:
        arr = np.load(io.BytesIO(raw_artifacts[name]), allow_pickle=False)
        if not isinstance(arr, np.ndarray) or arr.dtype != np.float32 or not np.array_equal(arr, tensor.detach().cpu().float().numpy()[0]):
            raise ValueError('saved latent differs from measured record')
    if not isinstance(image, torch.Tensor) or tuple(image.shape) != (1, 3, 512, 512) or not torch.isfinite(image).all():
        raise ValueError('invalid rendered image tensor')
    pixels = (image.detach().float().cpu().clamp(0, 1).permute(0, 2, 3, 1).numpy()[0] * 255).round().astype('uint8')
    with Image.open(io.BytesIO(raw_artifacts['image'])) as saved:
        if saved.format != 'PNG' or saved.mode != 'RGB' or not np.array_equal(np.asarray(saved), pixels):
            raise ValueError('saved PNG differs from measured image')
    # Ensure the record was not swapped between the initial read and validation.
    if _bytes(paths['record']) != raw_artifacts['record']:
        raise ValueError('record changed during verification')
    runtime = {'torch_version': str(torch.__version__), 'torch_cuda_version': torch.version.cuda}
    if kind == 'measured':
        props = torch.cuda.get_device_properties(torch.device(device))
        runtime.update(gpu_name=props.name, gpu_total_bytes=props.total_memory,
                       cuda_visible_device_count=torch.cuda.device_count())
    evidence = {'schema': SCHEMA, 'kind': kind, 'synthetic': kind == 'synthetic',
                'runtime': runtime, 'pair': row, 'manifest_raw_sha256': _hash(raw_manifest),
                'provenance_sha256': _hash(teacher.canonical(provenance)),
                'mode': settings['mode'], 'reward_weights': settings['reward_weights'],
                'device': str(device), 'thermal_state': thermal_state, 'prior_trajectories': prior_trajectories,
                'model_load_evidence_sha256': load_hash,
                'seconds': {'optimization': optimization, 'final_image_generation': generation, 'end_to_end': total},
                'scope': 'trajectory including callbacks plus final image generation; excludes input preparation, model loading and artifact encoding/writes',
                'timing_method': 'synchronized CUDA perf_counter wall time' if kind == 'measured' else 'synthetic injected clock and synchronization',
                'artifacts_sha256': {name: _hash(data) for name, data in raw_artifacts.items()},
                'limitations': ['Callable implementation, actual weights, scheduler, device isolation and cold/warm state require independent verification.',
                                'Hashes provide integrity, not proof of execution; synthetic measurements are not research evidence.']}
    teacher.atomic(Path(evidence_path), teacher.canonical(evidence) + b'\n', exclusive=True)
    return evidence
