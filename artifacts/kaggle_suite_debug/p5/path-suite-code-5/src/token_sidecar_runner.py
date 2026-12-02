"""Create a real token sidecar offline from an explicitly mounted SD-Turbo snapshot.

The teacher export's declared inventory binds every tokenizer and text-encoder
file to the supplied snapshot. Hashes are integrity checks, not authentication.
No model downloads, teacher generation, or test records are used.
"""
from __future__ import annotations

import argparse
import importlib.metadata
import json
from pathlib import Path
import re
import tempfile

import torch

from . import mapper_sweep, token_routing

SD_TURBO_REVISION = 'b261bac6fd2cf515557d5d0707481eafa0485ec2'
REQUIRED = {'text_encoder/config.json', 'text_encoder/model.fp16.safetensors',
            'tokenizer/merges.txt', 'tokenizer/vocab.json',
            'tokenizer/special_tokens_map.json', 'tokenizer/tokenizer_config.json'}
EMBEDDING_POLICY = 'SD-Turbo CLIPTextModel pooler_output, max_length padding/truncation'


def verify_snapshot(export, model_root):
    """Verify local tokenizer/encoder bytes against the teacher's declared hashes."""
    data, provenance = mapper_sweep.load_real_export(export)
    declared = provenance['declared_provenance']
    teacher = declared['teacher'].get('teacher_provenance', {})
    revision = declared['text_encoder']['revision']
    if (revision != SD_TURBO_REVISION or teacher.get('model_revisions', {}).get('sd_turbo') != revision
            or declared['text_encoder'].get('pooling') != EMBEDDING_POLICY
            or teacher.get('settings', {}).get('embedding') != EMBEDDING_POLICY):
        raise ValueError('teacher SD-Turbo revision or embedding policy mismatch')
    entries = teacher.get('model_hashes', {}).get('sd_turbo', {})
    if not isinstance(entries, dict) or not REQUIRED.issubset(entries):
        raise ValueError('teacher tokenizer/encoder inventory missing')
    expected = {k: v for k, v in entries.items() if k.startswith(('tokenizer/', 'text_encoder/'))}
    if any(not isinstance(v, str) or not re.fullmatch(r'[0-9a-f]{64}', v)
           or not re.fullmatch(r'(tokenizer|text_encoder)/[a-zA-Z0-9_.-]+', k)
           for k, v in expected.items()):
        raise ValueError('invalid tokenizer/encoder inventory')
    root = Path(model_root)
    actual = set()
    for directory in ('tokenizer', 'text_encoder'):
        path = root / directory
        if path.is_symlink() or not path.is_dir():
            raise ValueError('snapshot directory unavailable or unsafe')
        for item in path.rglob('*'):
            if item.is_symlink() or not item.is_file():
                raise ValueError('snapshot contains symlinks or non-files')
            actual.add(item.relative_to(root).as_posix())
    if actual != set(expected):
        raise ValueError('snapshot inventory differs from teacher inventory')
    if any(mapper_sweep.digest(root / name) != value for name, value in expected.items()):
        raise ValueError('snapshot hash mismatch')
    return data, provenance, expected


def create(export, model_root, output, *, device='cuda', max_sidecar_bytes=1073741824, atol=1e-5, rtol=1e-5):
    if device not in ('cpu', 'cuda') or type(max_sidecar_bytes) is not int or not 1 <= max_sidecar_bytes <= 2147483648:
        raise ValueError('invalid device or sidecar byte limit')
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not 0 <= v <= 0.01 for v in (atol, rtol)):
        raise ValueError('pool tolerances must be in [0, 0.01]')
    if device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable')
    data, provenance, hashes = verify_snapshot(export, model_root)
    from transformers import CLIPTextModel, CLIPTokenizer
    tokenizer = CLIPTokenizer.from_pretrained(str(Path(model_root) / 'tokenizer'), local_files_only=True)
    if tokenizer.model_max_length != 77:
        raise ValueError('unexpected SD-Turbo tokenizer model_max_length')
    encoder = CLIPTextModel.from_pretrained(str(Path(model_root) / 'text_encoder'),
                   variant='fp16', torch_dtype=torch.float16, local_files_only=True, use_safetensors=True)
    if encoder.config.max_position_embeddings != tokenizer.model_max_length:
        raise ValueError('tokenizer and encoder length mismatch')
    rows = sum(len(data[s][0]) for s in ('train', 'validation'))
    estimated = rows * tokenizer.model_max_length * (encoder.config.hidden_size * 4 + 1)
    if estimated > max_sidecar_bytes:
        raise ValueError('estimated token sidecar exceeds byte limit')
    # Detect mutation while loading before producing output.
    _, after, hashes_after = verify_snapshot(export, model_root)
    if provenance != after or hashes != hashes_after:
        raise ValueError('snapshot or export changed during model loading')
    packages = {}
    for name in ('transformers', 'tokenizers', 'safetensors'):
        packages[name] = importlib.metadata.version(name)
    metadata = {'tokenizer_revision': SD_TURBO_REVISION, 'encoder_revision': SD_TURBO_REVISION,
                'pooling': 'pooler_output', 'padding': 'max_length', 'truncation': True,
                'max_length': tokenizer.model_max_length, 'special_tokens_policy': 'CLIPTokenizer defaults; attention mask excludes padding',
                'model_repository': 'stabilityai/sd-turbo', 'model_files_sha256': hashes,
                'packages': packages, 'estimated_tensor_bytes': estimated,
                'max_sidecar_bytes': max_sidecar_bytes, 'runner_sha256': mapper_sweep.digest(Path(__file__))}
    destination = Path(output)
    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.sidecar-', dir=destination.parent) as temporary:
        staged = Path(temporary) / 'sidecar'
        result = token_routing.encode_sidecar(export, staged, tokenizer, encoder, metadata=metadata,
                                              mode='real', device=device, atol=atol, rtol=rtol)
        _, final_provenance, final_hashes = verify_snapshot(export, model_root)
        if final_provenance != provenance or final_hashes != hashes:
            raise ValueError('snapshot or export changed during encoding')
        if destination.exists():
            raise FileExistsError(destination)
        staged.rename(destination)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--export', required=True)
    parser.add_argument('--model-root', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    parser.add_argument('--max-sidecar-bytes', type=int, default=1073741824)
    parser.add_argument('--atol', type=float, default=1e-5)
    parser.add_argument('--rtol', type=float, default=1e-5)
    args = parser.parse_args()
    print(json.dumps(create(args.export, args.model_root, args.output, device=args.device,
                            max_sidecar_bytes=args.max_sidecar_bytes, atol=args.atol, rtol=args.rtol), sort_keys=True))


if __name__ == '__main__':
    main()
