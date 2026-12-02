"""Paired one-step ReNO trainer versus adapter diagnostic, not a reproduction claim.

Both arms share the locally constructed, patched models and exact saved latent.
The upstream arm executes the pinned trainer with a guidance/size proxy; the
per-component upstream arm isolates its source objective rather than its trainer.
"""
import hashlib
import importlib.metadata
import json
import math
import platform
import time
import traceback
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

try:
    from .reno_teacher import REWARD_WEIGHTS, regularizer
    from .reno_kaggle_diagnostic import load_objects, PROMPT, REVISIONS
    from .reno_pilot import sha256_file, verify_upstream_checkout
except ImportError:
    from reno_teacher import REWARD_WEIGHTS, regularizer
    from reno_kaggle_diagnostic import load_objects, PROMPT, REVISIONS
    from reno_pilot import sha256_file, verify_upstream_checkout


class _StopAfterStep(Exception):
    pass


class _CaptureSGD(torch.optim.SGD):
    def __init__(self, parameter, capture):
        super().__init__([parameter], lr=5, momentum=0.9, nesterov=True)
        self.parameter, self.capture = parameter, capture

    def step(self, closure=None):
        self.capture['clipped_gradient'] = self.parameter.grad.detach().cpu().clone()
        result = super().step(closure)
        self.capture['updated_latent'] = self.parameter.detach().cpu().clone()
        self.capture['momentum_buffer'] = self.state[self.parameter]['momentum_buffer'].detach().cpu().clone()
        raise _StopAfterStep


def _finite(tensor, label):
    if not torch.is_tensor(tensor) or not torch.isfinite(tensor).all():
        raise ValueError(f'nonfinite or missing {label}')
    return tensor


def _image_and_losses(z, prompt, generate, preprocess, scores):
    image = _finite(generate(z, prompt), 'image')
    processed = _finite(preprocess(image), 'processed image')
    losses = {name: _finite(scores[name](processed, prompt), name) for name, _ in REWARD_WEIGHTS}
    if any(loss.numel() != 1 for loss in losses.values()):
        raise ValueError('reward losses must be scalar')
    return image, processed, losses


def _summary(losses, z):
    total = sum(losses[name] * weight for name, weight in REWARD_WEIGHTS)
    penalty = regularizer(z)
    return {'losses': {name: float(losses[name].detach()) for name, _ in REWARD_WEIGHTS},
            'loss_dtypes': {name: str(losses[name].dtype) for name, _ in REWARD_WEIGHTS},
            'weighted_losses': {name: float((losses[name] * weight).detach()) for name, weight in REWARD_WEIGHTS},
            'reward_total': float(total.detach()), 'reward_total_dtype': str(total.dtype), 'regularizer': float(penalty.detach()),
            'regularizer_dtype': str(penalty.dtype),
            'objective': float((total + penalty.to(total.dtype)).detach())}


def adapter_step(initial, prompt, generate, preprocess, scores):
    z = torch.nn.Parameter(initial.detach().clone())
    image, _, losses = _image_and_losses(z, prompt, generate, preprocess, scores)
    summary = _summary(losses, z)
    total = sum(losses[name] * weight for name, weight in REWARD_WEIGHTS)
    (total + regularizer(z).to(total.dtype)).backward()
    capture = {'image': image.detach().cpu().clone(), 'raw_gradient': _finite(z.grad, 'gradient').detach().cpu().clone()}
    torch.nn.utils.clip_grad_norm_(z, 0.1, error_if_nonfinite=True)
    optimizer = _CaptureSGD(z, capture)
    try:
        optimizer.step()
    except _StopAfterStep:
        pass
    return summary, capture


class _RewardProxy:
    def __init__(self, name, weight, func, capture):
        self.name, self.weighting, self.func, self.capture = name, weight, func, capture

    def __call__(self, image, prompt):
        loss = self.func(image, prompt)
        self.capture[self.name] = loss.detach().cpu().clone()
        return loss


class _PipelineProxy:
    def __init__(self, generate, capture):
        self.generate, self.capture = generate, capture

    def apply(self, *, latents, prompt, generator, num_inference_steps):
        if num_inference_steps != 1:
            raise ValueError('unexpected upstream step count')
        image = self.generate(latents, prompt)
        self.capture['image'] = image.detach().cpu().clone()
        return image


def upstream_trainer_step(initial, prompt, generate, preprocess, scores, trainer_class):
    """Run real upstream trainer to its first optimizer step via a matched proxy."""
    z = torch.nn.Parameter(initial.detach().clone())
    capture, loss_capture = {}, {}
    z.register_hook(lambda grad: capture.__setitem__('raw_gradient', grad.detach().cpu().clone()))
    proxies = [_RewardProxy(name, weight, scores[name], loss_capture) for name, weight in REWARD_WEIGHTS]
    trainer = trainer_class(proxies, _PipelineProxy(generate, capture), n_iters=2,
                            n_inference_steps=1, seed=2718, log_metrics=False,
                            regularize=True, regularization_weight=0.01, grad_clip=0.1,
                            device=initial.device)
    # Upstream trainer's own transform factory is retained; verify it is not replaced.
    optimizer = _CaptureSGD(z, capture)
    try:
        trainer.train(z, prompt, optimizer)
    except _StopAfterStep:
        pass
    else:
        raise RuntimeError('upstream trainer did not reach first step')
    if set(loss_capture) != {name for name, _ in REWARD_WEIGHTS}:
        raise RuntimeError('upstream trainer did not evaluate all rewards')
    summary = _summary({name: loss.to(initial.device) for name, loss in loss_capture.items()}, initial)
    return summary, capture


def component_gradients(initial, prompt, generate, preprocess, scores, *, upstream_formula, total_dtype=None):
    """Recompute each isolated weighted loss to bound memory; compare both routes.

    upstream_formula follows the pinned trainer's explicit loss weighting and
    regularizer expression; these isolated calls are not trainer invocations.
    """
    out = {}
    for name, weight in REWARD_WEIGHTS:
        z = initial.detach().clone().requires_grad_(True)
        image = _finite(generate(z, prompt), 'image')
        processed = _finite(preprocess(image), 'processed image')
        processed.retain_grad()
        loss = _finite(scores[name](processed, prompt), name)
        (loss * weight).backward()
        out[name + '_image_gradient'] = _finite(processed.grad, name).detach().cpu().clone()
        out[name + '_latent_gradient'] = _finite(z.grad, name).detach().cpu().clone()
        del z, image, processed, loss
    z = initial.detach().clone().requires_grad_(True)
    if upstream_formula:
        norm = torch.linalg.vector_norm(z).to(torch.float32)
        penalty = 0.01 * (0.5 * norm**2 - (math.prod(z.shape[1:]) - 1) * torch.log(norm))
    else:
        penalty = regularizer(z)
    # In the joint objective upstream casts the regularizer to the reward total dtype.
    penalty.to(total_dtype or initial.dtype).backward()
    out['regularizer_gradient'] = _finite(z.grad, 'regularizer gradient').detach().cpu().clone()
    return out


def differences(a, b):
    if a.shape != b.shape or a.dtype != b.dtype:
        raise ValueError('incompatible comparison tensors')
    a, b = a.double(), b.double()
    diff = (a - b).flatten()
    denominator, other_norm = a.norm().item(), b.norm().item()
    return {'max_absolute': diff.abs().max().item(), 'l2': diff.norm().item(),
            'relative_l2': diff.norm().item() / denominator if denominator else None,
            'cosine_similarity': (torch.dot(a.flatten(), b.flatten()) / (denominator * other_norm)).item() if denominator and other_norm else None,
            'exact': bool(torch.equal(a, b)),
            'allclose_atol_1e-4_rtol_1e-4': bool(torch.allclose(a, b, atol=1e-4, rtol=1e-4))}


def run(config_path, output_dir):
    config = json.loads(Path(config_path).read_text())
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=False)
    report = {'status': 'started', 'scope': 'controlled_one_point_not_trajectory_or_constructor_equivalence',
              'prompt': PROMPT, 'weights': dict(REWARD_WEIGHTS), 'guidance_scale': 0.0,
              'pipeline_seed': 2718, 'latent_seed_cpu': 1729, 'revisions_expected': REVISIONS,
              'reference': 'pinned upstream trainer with guidance-0/512 proxy; locally wired shared constructors and candidate memsave patches',
              'limitations': ['Not an independent upstream constructor or unpatched upstream execution.',
                              'Guidance 0 is matched, unlike upstream trainer default 1.',
                              'Component gradients isolate source objective with recomputation, not trainer hooks.',
                              'A single point cannot establish trajectory equivalence or performance.']}
    start = time.monotonic()
    def save_report():
        (output / 'report.json').write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + '\n')
    save_report()
    try:
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA required')
        torch.cuda.reset_peak_memory_stats()
        props = torch.cuda.get_device_properties(torch.cuda.current_device())
        report['device'] = {'name': props.name, 'physical_vram_bytes': props.total_memory,
                            'uuid': str(getattr(props, 'uuid', 'unavailable'))}
        names = ['torch', 'torchvision', 'diffusers', 'transformers', 'accelerate', 'hpsv2', 'image-reward', 'memsave-torch']
        report['environment'] = {'python': platform.python_version(), 'platform': platform.platform(),
                                 'torch_cuda': torch.version.cuda, 'packages': {}}
        for name in names:
            try:
                report['environment']['packages'][name] = importlib.metadata.version(name)
            except importlib.metadata.PackageNotFoundError:
                report['environment']['packages'][name] = None
        report['runtime_manifest_sha256'] = sha256_file(config_path)
        report['phase'] = 'verify_and_load'; save_report()
        verify_upstream_checkout(config['checkout'])
        pipe, adapter_generate, preprocess, scores = load_objects(config['checkout'], config['roots'], config['revisions'], config['hashes'])
        from training.trainer import LatentNoiseTrainer
        from rewards.utils import clip_img_transform
        source = Path(__import__('inspect').getfile(LatentNoiseTrainer)).resolve()
        if source != Path(config['checkout']).resolve() / 'training/trainer.py':
            raise ValueError('trainer import did not resolve to verified checkout')
        report['upstream_commit_verified'] = 'bd6f6acfe369ee9c90e2c97c536113bdc1b6dcdb'
        report['trainer_source_sha256'] = sha256_file(source)
        report['project_source_sha256'] = {p.name: sha256_file(p) for p in sorted(Path(__file__).parent.glob('*.py'))}
        report['constructor_patches'] = {'dropout_replacements': pipe._reno_memsave_dropout_replacements,
                                         'convolution_backward': 'candidate dtype-preserving patch'}
        report['unet_time_cond_proj_dim'] = getattr(pipe.unet.config, 'time_cond_proj_dim', None)
        report['default_dimensions'] = [pipe.unet.config.sample_size * pipe.vae_scale_factor] * 2
        pipe.scheduler.set_timesteps(1, device='cuda')
        report['scheduler'] = {'class': type(pipe.scheduler).__name__, 'config': dict(pipe.scheduler.config),
                               'timesteps': pipe.scheduler.timesteps.cpu().tolist(),
                               'init_noise_sigma': float(pipe.scheduler.init_noise_sigma)}
        latent = torch.randn((1, 4, 64, 64), generator=torch.Generator(device='cpu').manual_seed(1729), dtype=torch.float32).to(torch.float16)
        save_file({'latent': latent.contiguous()}, str(output / 'input.safetensors'))
        report['saved_latent_sha256'] = sha256_file(output / 'input.safetensors')
        raw = latent.contiguous().view(torch.uint8).numpy().tobytes()
        report['latent_tensor_bytes_sha256'] = hashlib.sha256(raw).hexdigest()
        # Reload the same durable input rather than independently regenerating either arm.
        initial = load_file(str(output / 'input.safetensors'))['latent'].to('cuda')
        def upstream_generate(z, prompt):
            generator = torch.Generator(device=z.device).manual_seed(2718)
            return pipe.apply(latents=z, prompt=prompt, generator=generator, num_inference_steps=1,
                              guidance_scale=0.0, height=512, width=512)
        prepared = []
        original_prepare = pipe.prepare_latents
        def instrumented_prepare(*args, **kwargs):
            supplied = kwargs.get('latents', args[7] if len(args) > 7 else None)
            result = original_prepare(*args, **kwargs)
            if supplied is None:
                raise RuntimeError('pipeline did not supply expected latent')
            prepared.append((supplied.detach().cpu().clone(), result.detach().cpu().clone()))
            return result
        pipe.prepare_latents = instrumented_prepare
        report['phase'] = 'upstream_trainer_first_step'; save_report()
        us, ut = upstream_trainer_step(initial, PROMPT, upstream_generate, clip_img_transform(224), scores, LatentNoiseTrainer)
        report['upstream'] = us
        save_file({k: v.contiguous() for k, v in ut.items()}, str(output / 'upstream-step.safetensors'))
        report['upstream_step_sha256'] = sha256_file(output / 'upstream-step.safetensors'); save_report()
        report['phase'] = 'adapter_joint_first_step'; save_report()
        ads, adt = adapter_step(initial, PROMPT, adapter_generate, preprocess, scores)
        pipe.prepare_latents = original_prepare
        if len(prepared) != 2:
            raise RuntimeError('unexpected number of latent preparations')
        report['preparation'] = {'upstream_input_vs_saved': differences(latent, prepared[0][0]),
                                 'adapter_input_vs_saved': differences(latent, prepared[1][0]),
                                 'prepared_upstream_vs_adapter': differences(prepared[0][1], prepared[1][1]),
                                 'upstream_vs_sigma_scaled': differences(prepared[0][1], latent * report['scheduler']['init_noise_sigma'])}
        save_file({'upstream_input': prepared[0][0].contiguous(), 'upstream_output': prepared[0][1].contiguous(),
                   'adapter_input': prepared[1][0].contiguous(), 'adapter_output': prepared[1][1].contiguous()}, str(output / 'preparation.safetensors'))
        report['preparation_sha256'] = sha256_file(output / 'preparation.safetensors')
        report['adapter'] = ads
        save_file({k: v.contiguous() for k, v in adt.items()}, str(output / 'adapter-step.safetensors'))
        report['adapter_step_sha256'] = sha256_file(output / 'adapter-step.safetensors'); save_report()
        report['phase'] = 'component_gradients'; save_report()
        dtype_map = {'torch.float16': torch.float16, 'torch.float32': torch.float32, 'torch.bfloat16': torch.bfloat16, 'torch.float64': torch.float64}
        upstream_dtype = dtype_map[us['reward_total_dtype']]
        adapter_dtype = dtype_map[ads['reward_total_dtype']]
        uc = component_gradients(initial, PROMPT, upstream_generate, clip_img_transform(224), scores, upstream_formula=True, total_dtype=upstream_dtype)
        ac = component_gradients(initial, PROMPT, adapter_generate, preprocess, scores, upstream_formula=False, total_dtype=adapter_dtype)
        tensors = {'upstream_' + k: v.contiguous() for k, v in {**ut, **uc}.items()}
        tensors.update({'adapter_' + k: v.contiguous() for k, v in {**adt, **ac}.items()})
        save_file(tensors, str(output / 'paired.safetensors'))
        report['paired_sha256'] = sha256_file(output / 'paired.safetensors')
        report['tensor_comparisons'] = {k: differences({**ut, **uc}[k], {**adt, **ac}[k]) for k in {**ut, **uc}}
        report['scalar_differences'] = {key: {name: ads[key][name] - us[key][name] for name in us[key]}
                                        for key in ('losses', 'weighted_losses')}
        report['scalar_differences'].update({key: ads[key] - us[key] for key in ('reward_total', 'regularizer', 'objective')})
        report['loss_dtypes_match'] = us['loss_dtypes'] == ads['loss_dtypes']
        report['status'] = 'completed_unverified'
        report['phase'] = 'completed'
    except BaseException as exc:
        report['status'] = 'failed'
        report['error_type'] = type(exc).__name__
        (output / 'traceback.txt').write_text(traceback.format_exc())
        raise
    finally:
        report['elapsed_seconds'] = time.monotonic() - start
        if torch.cuda.is_available():
            report['peak_allocated_bytes'] = torch.cuda.max_memory_allocated()
            report['peak_reserved_bytes'] = torch.cuda.max_memory_reserved()
        save_report()
