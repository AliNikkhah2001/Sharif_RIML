"""Token sidecars and bounded M1 routing controls; no test or teacher generation.

Existing exports contain pooled vectors only. Use a separately loaded, frozen
matching tokenizer/encoder to make a sidecar; the caller must verify revisions
and environment. This module does not download models or submit jobs.

Local workflow: call encode_sidecar with a frozen matching tokenizer and encoder;
call stage_a_matrix and write the returned JSON. Run each index separately with
`python -m src.token_routing --data EXPORT --sidecar SIDECAR --mode real
--config MATRIX --trial 0 --output RUN0 --device cpu` (then indices 1 and 2).
The existing runner selects checkpoints using validation latent MSE only; this
is not the Section 8 proposed official-VQA architecture selection. Use
stage_b_predictions for validation-only strength calibration after a separately
registered selection. This utility neither scores images nor chooses a winner.
The two-block option applies two attention blocks at the same downsampled level;
profile before running it. Additional no-prompt controls require a separate
fresh M1 with no_prompt=True and the same training budget.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from . import mapper_sweep
from .production_mappers import MapperConfig


@torch.no_grad()
def encode_sidecar(export_dir, output_dir, tokenizer, encoder, *, metadata, mode='real', device='cpu', atol=1e-5, rtol=1e-5):
    """Encode train/validation prompts in export order, matching stored pooled states.

    Metadata must include pinned tokenizer and encoder revisions, pooling,
    padding, truncation and maximum length. Assumes CLIP's pooler_output and
    last_hidden_state. The encoder attention mask follows its own config, while
    mapper routing always masks padding. Export identity is hash-bound, not authenticated.
    """
    required = ('tokenizer_revision', 'encoder_revision', 'pooling', 'padding', 'truncation', 'max_length', 'special_tokens_policy')
    if not isinstance(metadata, dict) or any(k not in metadata for k in required):
        raise ValueError('complete tokenizer and encoder metadata required')
    if any(not isinstance(metadata[k], str) or not metadata[k].strip() for k in (*required[:3], 'special_tokens_policy')):
        raise ValueError('revisions and pooling must be nonempty strings')
    if metadata['pooling'] != 'pooler_output' or metadata['padding'] != 'max_length' or metadata['truncation'] is not True or type(metadata['max_length']) is not int or metadata['max_length'] < 1:
        raise ValueError('unsupported tokenization or pooling policy')
    if mode not in ('real', 'synthetic-fixture'):
        raise ValueError('invalid mode')
    if any(isinstance(x, bool) or not isinstance(x, (float, int)) or not 0 <= x < float('inf') for x in (atol, rtol)):
        raise ValueError('invalid pooling tolerances')
    load = mapper_sweep.load_real_export if mode == 'real' else mapper_sweep.load_fixture
    data, provenance = load(export_dir)
    manifest = mapper_sweep.read_json(Path(export_dir) / 'manifest.json')
    if mode == 'real' and metadata['encoder_revision'] != provenance['declared_provenance']['text_encoder']['revision']:
        raise ValueError('encoder revision differs from export')
    encoder = encoder.to(device).eval()
    for p in encoder.parameters():
        p.requires_grad_(False)
    dest = Path(output_dir)
    dest.mkdir(parents=True, exist_ok=False)
    hashes = {}
    for split in ('train', 'validation'):
        states, masks, pools = [], [], []
        for row in (r for r in manifest['prompts'] if r['split'] == split):
            encoded = tokenizer(row['text'], padding='max_length', truncation=True,
                                max_length=metadata['max_length'], return_tensors='pt')
            ids = encoded['input_ids'].to(device)
            mask = encoded['attention_mask'].to(device)
            if ids.shape != (1, metadata['max_length']) or mask.shape != ids.shape or not torch.all((mask == 0) | (mask == 1)) or not mask.bool().any():
                raise ValueError('invalid tokenizer output')
            kwargs = {'input_ids': ids}
            if getattr(encoder.config, 'use_attention_mask', False):
                kwargs['attention_mask'] = mask
            result = encoder(**kwargs)
            token = result.last_hidden_state.detach().float().cpu()
            pool = result.pooler_output.detach().float().cpu()
            n = len(row['noise_seeds'])
            states.extend([token] * n)
            masks.extend([mask.bool().cpu()] * n)
            pools.extend([pool] * n)
        tokens, mask, pooled = map(torch.cat, (states, masks, pools))
        if pooled.shape != data[split][1].shape or not torch.allclose(pooled, data[split][1], atol=atol, rtol=rtol):
            raise ValueError(f'{split} pooled embeddings do not match teacher export')
        if tokens.ndim != 3 or tokens.shape[:2] != mask.shape or not torch.isfinite(tokens).all():
            raise ValueError('invalid token encoder output')
        path = dest / f'{split}.safetensors'
        save_file({'tokens': tokens.contiguous(), 'mask': mask.contiguous()}, str(path))
        hashes[split] = mapper_sweep.digest(path)
    info = {'schema': 'mapper-token-sidecar-v1', 'mode': mode, 'provenance': provenance,
            'metadata': metadata, 'pool_atol': atol, 'pool_rtol': rtol, 'files': hashes,
            'encoder_dtype': str(next(encoder.parameters()).dtype), 'encoder_device': str(device),
            'torch_version': str(torch.__version__),
            'limitations': 'Declared revisions and pooled equality do not authenticate encoder or prove token semantics.'}
    mapper_sweep.write_json(dest / 'manifest.json', info)
    return info


def load_sidecar(export_dir, sidecar_dir, *, mode):
    """Return aligned CPU datasets with token states; verify hashes and row alignment."""
    if mode not in ('real', 'synthetic-fixture'):
        raise ValueError('invalid mode')
    load = mapper_sweep.load_real_export if mode == 'real' else mapper_sweep.load_fixture
    data, provenance = load(export_dir)
    root = Path(sidecar_dir)
    info = mapper_sweep.read_json(root / 'manifest.json')
    if info.get('schema') != 'mapper-token-sidecar-v1' or info.get('mode') != mode or info.get('provenance') != provenance:
        raise ValueError('sidecar provenance mismatch')
    if set(info.get('files', {})) != {'train', 'validation'}:
        raise ValueError('sidecar must contain only train and validation')
    for split in ('train', 'validation'):
        path = root / f'{split}.safetensors'
        before = mapper_sweep.digest(path)
        if before != info['files'][split]:
            raise ValueError('sidecar hash mismatch')
        t = load_file(str(path), device='cpu')
        if mapper_sweep.digest(path) != before or set(t) != {'tokens', 'mask'}:
            raise ValueError('sidecar changed or tensor names invalid')
        token, mask = t['tokens'], t['mask']
        if token.ndim != 3 or token.shape[0] != len(data[split][0]) or token.shape[1] < 1 or token.shape[2] < 1 or token.dtype != torch.float32 or not torch.isfinite(token).all():
            raise ValueError('invalid sidecar token states')
        if mask.shape != token.shape[:2] or mask.dtype != torch.bool or not mask.any(dim=1).all():
            raise ValueError('invalid sidecar mask')
        data[split] = (*data[split], token, mask)
    if data['train'][3].shape[1:] != data['validation'][3].shape[1:]:
        raise ValueError('sidecar split token shapes differ')
    return data, {**provenance, 'token_sidecar_sha256': mapper_sweep.digest(root / 'manifest.json')}


def stage_a_matrix(base_model, training, *, epochs, eval_seed, sample_steps, wall_seconds_cap, token_dim, heads):
    """Three training trials only; optional no-prompt control is separately trained."""
    base = dict(base_model)
    if any(k in base for k in ('token_dim', 'routing_blocks', 'attention_heads', 'no_prompt')):
        raise ValueError('routing settings belong to the staged plan')
    if base.get('kind') != 'm1':
        raise ValueError('staged architecture comparison requires M1')
    models = [base, {**base, 'token_dim': token_dim, 'attention_heads': heads, 'routing_blocks': 1},
              {**base, 'token_dim': token_dim, 'attention_heads': heads, 'routing_blocks': 2}]
    for model in models:
        MapperConfig(**model)
    common = dict(training=dict(training), epochs=epochs, eval_seed=eval_seed,
                  sample_steps=sample_steps, wall_seconds_cap=wall_seconds_cap)
    matrix = {'schema': 'mapper-sweep-v1', 'trials': [
        dict(model=m, **{**common, 'training': dict(common['training'])}) for m in models]}
    for i in range(3):
        mapper_sweep.trial_spec(matrix, i)
    return matrix


def stage_b_predictions(model, z, text, *, tokens=None, mask=None):
    """Calibration predictions only, without teacher targets or score selection."""
    if model.training or model.config.kind != 'm1':
        raise ValueError('evaluation-mode M1 required')
    mapped = model.map(z, text, tokens=tokens, mask=mask)
    return {a: z.clone() if a == 0 else mapped.clone() if a == 1 else z + a * (mapped - z)
            for a in (0., .5, 1., 1.5)}


def shuffled_prompt_ids(rows, *, seed):
    """Deterministic within-category derangement at prompt level, not seed level."""
    if type(seed) is not int or seed < 0:
        raise ValueError('seed must be nonnegative integer')
    categories, ids = {}, set()
    for row in rows:
        if row.get('split') != 'validation' or not isinstance(row.get('id'), str) or not row['id'] or not isinstance(row.get('category'), str) or not row['category'] or row['id'] in ids:
            raise ValueError('unique validation prompt IDs and categories required')
        ids.add(row['id'])
        categories.setdefault(row['category'], []).append(row['id'])
    if not ids or any(len(group) < 2 for group in categories.values()):
        raise ValueError('each category requires at least two validation prompts')
    result = {}
    for group in categories.values():
        ordered = sorted(group, key=lambda x: hashlib.sha256(json.dumps([seed, x], ensure_ascii=False).encode()).digest())
        result.update(zip(ordered, ordered[1:] + ordered[:1]))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', required=True)
    parser.add_argument('--sidecar', required=True)
    parser.add_argument('--mode', choices=('real', 'synthetic-fixture'), required=True)
    parser.add_argument('--config', required=True, help='stage A mapper-sweep-v1 JSON')
    parser.add_argument('--trial', type=int, choices=(0, 1, 2), required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    args = parser.parse_args()
    matrix = mapper_sweep.read_json(args.config)
    if len(matrix.get('trials', [])) != 3:
        raise ValueError('stage A requires exactly three trials')
    trials = [mapper_sweep.trial_spec(matrix, i) for i in range(3)]
    configs = [x[1] for x in trials]
    if [x.routing_blocks for x in configs] != [0, 1, 2] or any(x.kind != 'm1' or x.no_prompt for x in configs):
        raise ValueError('stage A must be baseline, one and two routing blocks')
    shared = lambda trial: {k: v for k, v in trial.items() if k != 'model'}
    if any(shared(x[0]) != shared(trials[0][0]) for x in trials[1:]):
        raise ValueError('stage A training budgets must match')
    for field in ('channels', 'text_dim', 'width'):
        if len({getattr(c, field) for c in configs}) != 1:
            raise ValueError('stage A backbone settings must match')
    if configs[1].token_dim != configs[2].token_dim or configs[1].attention_heads != configs[2].attention_heads:
        raise ValueError('routing width and heads must match')
    data, provenance = load_sidecar(args.data, args.sidecar, mode=args.mode)
    if args.trial == 0:
        data = {split: tensors[:3] for split, tensors in data.items()}
    result = mapper_sweep.run_trial(matrix, args.trial, data, provenance, args.output, device=args.device)
    print(json.dumps(result, sort_keys=True))


if __name__ == '__main__':
    main()
