"""Experimental four-reward ReNO diagnostic; not a validated reproduction.

Requires independently staged, reviewed local inputs. No acquisition, install,
provider launch or rights determination occurs here. This loader does not prove
file consumption, immutable staging, or upstream numerical equivalence.
"""
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
import traceback

import torch

try:
    from .reno_local_constructors import create_plan
    from .reno_pilot import sha256_file, write_diagnostic
    from .reno_teacher import REWARD_WEIGHTS, diagnostic_gradient
    from .reno_upstream_adapter import bind_upstream
except ImportError:
    from reno_local_constructors import create_plan
    from reno_pilot import sha256_file, write_diagnostic
    from reno_teacher import REWARD_WEIGHTS, diagnostic_gradient
    from reno_upstream_adapter import bind_upstream

REVISIONS = {
    'sd_turbo': 'b261bac6fd2cf515557d5d0707481eafa0485ec2',
    'laion_clip': '1c2b8495b28150b8a4922ee1c8edee224c284c0c',
    'hps': '697403c78157020a1ae59d23f111aa58ced35b0a',
    'image_reward': '5736be03b2652728fb87788c9797b0570450ab72',
    'pickscore': 'a4e4367c6dfa7288a00c550414478f865b875800',
    'bert_tokenizer': '86b5e0934494bd15c9632b12f734a8a67f723594',
}
PROMPT = 'A red cube beside a blue sphere.'


def _freeze(module, device, dtype):
    module = module.to(device=device, dtype=dtype).eval()
    for p in module.parameters():
        p.requires_grad_(False)
    return module


def _replace_broken_memsave_dropout(root):
    """Use PyTorch dropout for a pinned memsave wrapper that passes a method as bool.

    This is a candidate compatibility change, not proof of teacher equivalence.
    Preserve each module's p and training state; all inference models are frozen.
    """
    def is_broken(module):
        return (type(module).__module__ == 'memsave_torch.nn.Dropout'
                and type(module).__name__ == 'MemSaveDropout')

    if is_broken(root):
        raise ValueError('dropout root cannot be replaced in place')
    replacements = {}
    visited = set()

    def visit(module):
        if id(module) in visited:
            return
        visited.add(id(module))
        # named_children() deduplicates aliases, leaving shared registrations broken.
        for name, child in list(module._modules.items()):
            if child is None:
                continue
            if is_broken(child):
                if id(child) not in replacements:
                    replacement = torch.nn.Dropout(p=child.p, inplace=child.inplace)
                    replacement.train(child.training)
                    replacements[id(child)] = replacement
                setattr(module, name, replacements[id(child)])
            else:
                visit(child)

    visit(root)
    return len(replacements)


def _patch_memsave_conv_backward(conv_function):
    """Fix pinned memsave's FP32 placeholder tensors in convolution backward.

    The upstream implementation creates missing frozen-parameter inputs using
    torch.zeros without a dtype. Preserve the gradient's dtype instead. This is
    a candidate compatibility fix, not evidence of numerical equivalence.
    """
    def backward(ctx, grad_output):
        saved = iter(ctx.saved_tensors)
        weight = next(saved) if ctx.needs_input_grad[0] else None
        x = next(saved) if ctx.needs_input_grad[1] else None
        if x is None:
            x = torch.zeros(ctx.x_shape, device=ctx.device, dtype=grad_output.dtype)
        if weight is None:
            weight = torch.zeros(ctx.weight_shape, device=ctx.device, dtype=grad_output.dtype)
        grad_x, grad_weight, grad_bias = torch.ops.aten.convolution_backward(
            grad_output, x, weight, [weight.shape[0]] if ctx.bias_exists else None,
            ctx.stride, ctx.padding, ctx.dilation, ctx.transposed, ctx.output_padding,
            ctx.groups, ctx.needs_input_grad[:3])
        return grad_x, grad_weight, grad_bias, None, None, None, None, None, None

    conv_function.backward = staticmethod(backward)


def _safe_load(path):
    # Never fall back to unrestricted pickle if a checkpoint is incompatible.
    return torch.load(str(path), map_location='cpu', weights_only=True)


def _prepare_hps_bpe(bpe):
    # HPS creates its global tokenizer during package import. Require the exact
    # staged bytes next to the installed tokenizer before importing the package.
    import importlib.util
    spec = importlib.util.find_spec('hpsv2')
    if spec is None or not spec.submodule_search_locations:
        raise RuntimeError('hpsv2 wheel is not installed')
    target = Path(next(iter(spec.submodule_search_locations))) / 'src/open_clip/bpe_simple_vocab_16e6.txt.gz'
    if not target.is_file() or sha256_file(target) != sha256_file(bpe):
        raise RuntimeError('stage matching reviewed HPS BPE beside installed tokenizer before starting a fresh process')
    if 'hpsv2' in sys.modules:
        raise RuntimeError('HPS was imported before BPE validation')


def load_objects(checkout, roots, revisions, hashes):
    """Construct pinned upstream classes from staged local files.

    The manually wired constructors are experimental and must be compared to
    upstream. Scorers and generator remain resident on one CUDA device. Uses
    upstream memsave, but its candidate implementation is not validated.
    """
    if revisions != REVISIONS:
        raise ValueError('model revisions do not match this diagnostic')
    create_plan(checkout, roots, revisions, hashes)
    if os.environ.get('HF_HUB_OFFLINE') != '1' or os.environ.get('TRANSFORMERS_OFFLINE') != '1':
        raise RuntimeError('offline environment flags must be set before process start')
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required')
    _prepare_hps_bpe(Path(roots['hps_tokenizer']) / 'bpe_simple_vocab_16e6.txt.gz')
    sys.path.insert(0, str(Path(checkout).resolve()))
    from models.RewardStableDiffusion import RewardStableDiffusion
    from rewards.utils import clip_img_transform
    from rewards.hps import HPSLoss
    from rewards.imagereward import ImageRewardLoss
    from rewards.clip import CLIPLoss
    from rewards.pickscore import PickScoreLoss
    from rewards.base_reward import BaseRewardLoss
    from hpsv2.src.open_clip import create_model, get_tokenizer
    from transformers import AutoProcessor, CLIPModel, BertTokenizer
    from diffusers import EulerDiscreteScheduler
    from ImageReward.ImageReward import ImageReward
    from ImageReward.models.BLIP import blip_pretrain
    import memsave_torch.nn
    from memsave_torch.nn.functional.Conv import _MemSaveConv

    _patch_memsave_conv_backward(_MemSaveConv)
    device, dtype = torch.device('cuda', torch.cuda.current_device()), torch.float16
    processor = AutoProcessor.from_pretrained(roots['laion_clip'], local_files_only=True)
    pipe = RewardStableDiffusion.from_pretrained(roots['sd_turbo'], torch_dtype=dtype,
        variant='fp16', use_safetensors=True, local_files_only=True, memsave=True).to(device)
    for name in ('vae', 'unet', 'text_encoder'):
        _freeze(getattr(pipe, name), device, dtype)
    if not isinstance(pipe.scheduler, EulerDiscreteScheduler) or pipe.scheduler.config.timestep_spacing != 'trailing':
        raise RuntimeError('unexpected SD-Turbo scheduler')

    # HPS factory reads a local OpenCLIP-format file using torch.load. Explicitly
    # enforce weights_only even on older torch versions; no unsafe fallback.
    original_load = torch.load
    def safe_torch_load(*args, **kwargs):
        kwargs['weights_only'] = True
        return original_load(*args, **kwargs)
    try:
        torch.load = safe_torch_load
        # Preserve the upstream constructor's dtype argument, despite the
        # candidate OpenCLIP API accepting precision strings in other paths.
        hps_model = create_model('ViT-H-14', str(Path(roots['laion_clip']) / 'open_clip_pytorch_model.bin'),
                                 precision=dtype, device=device)
    finally:
        torch.load = original_load
    checkpoint = _safe_load(Path(roots['hps']) / 'HPS_v2.1_compressed.pt')
    hps_model.load_state_dict(checkpoint['state_dict'], strict=True)
    del checkpoint
    hps = HPSLoss.__new__(HPSLoss)
    BaseRewardLoss.__init__(hps, 'HPS', 5.0)
    hps.hps_tokenizer = get_tokenizer('ViT-H-14')
    hps.hps_model = _freeze(memsave_torch.nn.convert_to_memory_saving(hps_model), device, dtype)
    hps.hps_model.set_grad_checkpointing(True)

    # BLIP's imported function otherwise fetches a floating BERT tokenizer.
    tokenizer = BertTokenizer.from_pretrained(roots['bert_tokenizer'], local_files_only=True)
    tokenizer.add_special_tokens({'bos_token': '[DEC]'})
    tokenizer.add_special_tokens({'additional_special_tokens': ['[ENC]']})
    tokenizer.enc_token_id = tokenizer.additional_special_tokens_ids[0]
    old_tokenizer = blip_pretrain.init_tokenizer
    try:
        blip_pretrain.init_tokenizer = lambda: tokenizer
        ir_model = ImageReward(device=device, med_config=str(Path(roots['image_reward']) / 'med_config.json'))
    finally:
        blip_pretrain.init_tokenizer = old_tokenizer
    state = _safe_load(Path(roots['image_reward']) / 'ImageReward.pt')
    ir_model.load_state_dict(state, strict=True)
    del state
    ir = ImageRewardLoss.__new__(ImageRewardLoss)
    ir.name, ir.weighting, ir.dtype = 'ImageReward', 1.0, dtype
    ir.imagereward_model = _freeze(ir_model, device, dtype)

    clip = CLIPLoss.__new__(CLIPLoss)
    BaseRewardLoss.__init__(clip, 'CLIP', 1.0)
    clip.tokenizer = processor
    model = CLIPModel.from_pretrained(roots['laion_clip'], local_files_only=True, use_safetensors=True)
    clip.clip_model = _freeze(memsave_torch.nn.convert_to_memory_saving(model), device, dtype)
    clip.clip_model.gradient_checkpointing_enable()

    pick = PickScoreLoss.__new__(PickScoreLoss)
    BaseRewardLoss.__init__(pick, 'PickScore', 0.05)
    pick.tokenizer = processor
    # PickScore's pinned configuration explicitly declares CLIPModel. Avoid
    # AutoModel's eager registry traversal, which imports incompatible timm APIs.
    model = CLIPModel.from_pretrained(roots['pickscore'], local_files_only=True, use_safetensors=True)
    pick.pickscore_model = _freeze(memsave_torch.nn.convert_to_memory_saving(model), device, dtype)
    # Upstream private API: fail instead of silently changing implementation.
    pick.pickscore_model._set_gradient_checkpointing(True)
    # The pinned memsave Dropout passes self.train (a method) instead of the
    # boolean self.training to torch.dropout. The replacement is explicit and
    # candidate-only; diagnostic agreement still requires measurement.
    modules = {'unet': pipe.unet, 'vae': pipe.vae, 'text_encoder': pipe.text_encoder,
               'hps': hps.hps_model, 'image_reward': ir.imagereward_model,
               'clip': clip.clip_model, 'pickscore': pick.pickscore_model}
    counts = {name: _replace_broken_memsave_dropout(module) for name, module in modules.items()}
    if counts['unet'] == 0:
        raise RuntimeError('expected memsave dropout replacements in UNet; inspect pinned conversion')
    pipe._reno_memsave_dropout_replacements = counts
    generate, preprocess, scores = bind_upstream(checkout, pipe, clip_img_transform, [hps, ir, clip, pick], seed=2718)
    return pipe, generate, preprocess, scores


def run(config_path, output_dir, mode):
    """Run exactly one joint or sequential gradient diagnostic in a fresh process."""
    if mode not in ('joint', 'sequential'):
        raise ValueError('mode must be joint or sequential')
    config = json.loads(Path(config_path).read_text())
    if config.get('rights_reviewed_for_exact_use') is not True:
        raise RuntimeError('resolve and review rights for exact use before loading')
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=False)
    record = {'status': 'started', 'scope': 'exploratory_one_point_not_validated_teacher',
              'mode': mode, 'prompt': PROMPT, 'latent_seed_cpu': 1729, 'pipeline_seed_cuda': 2718,
              'reward_weights': dict(REWARD_WEIGHTS), 'revisions_expected': REVISIONS,
              'limitations': ['User declarations and hashes do not establish legal rights or provenance.',
                              'Offline flags are not a network sandbox.', 'No measured teacher equivalence.',
                              'No provider quota, watchdog or retention guarantee.']}
    def save():
        (out / 'report.json').write_text(json.dumps(record, indent=2, sort_keys=True, allow_nan=False) + '\n')
    start = time.monotonic()
    record['phase'] = 'hardware_and_environment'
    save()
    try:
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA required')
        torch.cuda.reset_peak_memory_stats()
        props = torch.cuda.get_device_properties(torch.cuda.current_device())
        record['device'] = {'name': props.name, 'physical_vram_bytes': props.total_memory,
                            'visible_gpu_count': torch.cuda.device_count(),
                            'assignment_14_gib_exceeded': props.total_memory > 14 * 1024**3}
        packages = ('torch', 'torchvision', 'diffusers', 'transformers', 'tokenizers', 'accelerate',
                    'huggingface-hub', 'safetensors', 'hpsv2', 'image-reward', 'memsave-torch')
        versions = {}
        for name in packages:
            try:
                versions[name] = importlib.metadata.version(name)
            except importlib.metadata.PackageNotFoundError:
                versions[name] = None
        record['environment'] = {'python': platform.python_version(), 'platform': platform.platform(),
                                 'packages': versions, 'torch_cuda': torch.version.cuda}
        record['device']['uuid'] = str(getattr(props, 'uuid', 'unavailable'))
        record['input_manifest_sha256'] = sha256_file(config_path)
        record['project_source_sha256'] = {p.name: sha256_file(p) for p in sorted(Path(__file__).parent.glob('*.py'))}
        try:
            smi = subprocess.run(['nvidia-smi', '--query-gpu=uuid,name,memory.total,memory.used,driver_version',
                                  '--format=csv,noheader,nounits'], capture_output=True, text=True, check=True, timeout=5)
            record['nvidia_smi_before_load'] = smi.stdout.strip()
        except (OSError, subprocess.SubprocessError):
            record['nvidia_smi_before_load'] = None
        record['phase'] = 'input_verification_and_model_loading'
        save()
        t = time.monotonic()
        pipe, generate, preprocess, scores = load_objects(config['checkout'], config['roots'], config['revisions'], config['hashes'])
        torch.cuda.synchronize()
        record['load_seconds'] = time.monotonic() - t
        record['memsave_dropout_replacements'] = pipe._reno_memsave_dropout_replacements
        record['scheduler'] = dict(pipe.scheduler.config)
        pipe.scheduler.set_timesteps(1, device='cuda')
        record['scheduler_timesteps'] = pipe.scheduler.timesteps.cpu().tolist()
        record['scheduler_init_noise_sigma'] = float(pipe.scheduler.init_noise_sigma)
        record['latent_construction'] = 'CPU FP32 torch.randn then cast FP16; upstream CLI uses CUDA FP16 RNG'
        record['generator_guidance'] = 0.0
        record['upstream_default_guidance'] = 1.0
        z = torch.randn((1, 4, 64, 64), generator=torch.Generator(device='cpu').manual_seed(1729), dtype=torch.float32).to('cuda', dtype=torch.float16)
        record['phase'] = 'four_reward_gradient'
        save()
        t = time.monotonic()
        result = diagnostic_gradient(z, PROMPT, generate, preprocess, scores, mode=mode)
        torch.cuda.synchronize()
        record['diagnostic_seconds'] = time.monotonic() - t
        write_diagnostic(out / 'diagnostic.json', result, mode=mode)
        record['diagnostic_sha256'] = sha256_file(out / 'diagnostic.json')
        record['losses'] = result['losses']
        record['weighted_reward_loss'] = result['weighted_reward_loss']
        record['regularizer'] = result['regularizer']
        record['gradient_norm'] = result['gradient'].float().norm().item()
        record['peak_allocated_bytes'] = torch.cuda.max_memory_allocated()
        record['peak_reserved_bytes'] = torch.cuda.max_memory_reserved()
        record['status'] = 'completed_unverified'
        record['phase'] = 'completed'
    except BaseException as exc:
        record['status'] = 'failed'
        record['error_type'] = type(exc).__name__
        # Tracebacks may contain local paths, URLs or credentials: review before sharing.
        (out / 'traceback.txt').write_text(traceback.format_exc())
        raise
    finally:
        if torch.cuda.is_available():
            try:
                record['peak_allocated_bytes'] = torch.cuda.max_memory_allocated()
                record['peak_reserved_bytes'] = torch.cuda.max_memory_reserved()
            except Exception:
                pass
        record['elapsed_seconds'] = time.monotonic() - start
        save()
