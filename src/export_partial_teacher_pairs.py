#!/usr/bin/env python3
"""Export completed exploratory ReNO pairs without claiming a full real export.

The expscale teacher kernels stopped on the cooperative deadline, so validation
is short of the manifest. Each included record is checked with
``real_teacher_dataset.read_record`` against the original shard manifest.
The output schema is intentionally not ``mapper-real-export-v1``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch
from safetensors.torch import save_file

from . import real_teacher_dataset as teacher


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _mean_cosine(rows: list[dict], same_prompt: bool) -> dict:
    grouped: dict[str, list[torch.Tensor]] = {}
    for row in rows:
        grouped.setdefault(row['prompt_id'], []).append(row['delta'])
    cosines = []
    if same_prompt:
        for vectors in grouped.values():
            for i in range(len(vectors)):
                for j in range(i + 1, len(vectors)):
                    cosines.append(torch.nn.functional.cosine_similarity(vectors[i], vectors[j], dim=0))
    else:
        prompts = list(grouped)
        for i, left_id in enumerate(prompts):
            for right_id in prompts[i + 1:]:
                # One pair of seeds is enough to see cross-prompt alignment.
                cosines.append(torch.nn.functional.cosine_similarity(
                    grouped[left_id][0], grouped[right_id][0], dim=0))
    if not cosines:
        return {'n': 0, 'mean': None}
    stacked = torch.stack(cosines).float()
    return {'n': int(stacked.numel()), 'mean': float(stacked.mean())}


def _load_shard(root: Path, shard_index: int, shard_count: int):
    manifest_raw = (root / 'manifest.json').read_bytes()
    manifest = teacher.td._parse(manifest_raw)
    provenance = teacher.td._parse((root / 'provenance.json').read_bytes())
    if provenance.get('manifest_raw_sha256') != hashlib.sha256(manifest_raw).hexdigest():
        raise ValueError(f'{root} provenance manifest hash mismatch')
    info = teacher.td._parse((root / 'shard.json').read_bytes())
    if info.get('shard_index') != shard_index or info.get('shard_count') != shard_count:
        raise ValueError(f'{root} shard identity mismatch')
    keys = teacher.shard_keys(manifest, ('train', 'validation'), shard_index, shard_count)
    loaded = {}
    for key in keys:
        path = root / 'records' / teacher.key_name(key)
        if path.is_symlink() or not path.is_file():
            continue
        tensors, _teacher_meta = teacher.read_record(path, manifest, key, provenance)
        loaded[key] = tensors
    return manifest, hashlib.sha256(manifest_raw).hexdigest(), keys, loaded


def export(shards: list[tuple[Path, int]], output: Path, shard_count: int) -> dict:
    if output.exists():
        raise ValueError(f'output already exists: {output}')
    loaded_by_shard = []
    manifest = None
    manifest_sha = None
    for root, index in shards:
        this_manifest, this_sha, keys, loaded = _load_shard(root, index, shard_count)
        if manifest is None:
            manifest, manifest_sha = this_manifest, this_sha
        elif this_sha != manifest_sha:
            raise ValueError('shard manifests differ')
        loaded_by_shard.append((index, keys, loaded))

    by_key = {}
    assigned = {}
    for index, keys, loaded in loaded_by_shard:
        overlap = set(keys) & set(assigned)
        if overlap:
            raise ValueError(f'shard {index} overlaps {len(overlap)} keys')
        assigned.update({key: index for key in keys})
        for key, tensors in loaded.items():
            if key not in keys:
                raise ValueError('record outside shard assignment')
            by_key[key] = (index, tensors)

    buckets = {split: [] for split in ('train', 'validation')}
    missing = []
    for row in manifest['prompts']:
        if row['split'] not in buckets:
            raise ValueError(f"refusing split {row['split']}")
        for seed in row['noise_seeds']:
            key = (row['id'], seed)
            if key not in assigned:
                raise ValueError(f'{key} is not assigned to a provided shard')
            found = by_key.get(key)
            if found is None:
                missing.append({'prompt_id': row['id'], 'seed': seed, 'split': row['split'],
                                'category': row.get('category'), 'shard_index': assigned[key]})
                continue
            index, tensors = found
            initial = tensors['initial_latent']
            target = tensors['optimized_latent']
            text = tensors['prompt_embedding']
            if initial.shape[0] != 1 or target.shape != initial.shape or text.shape[0] != 1:
                raise ValueError(f'unexpected tensor shape for {key}')
            buckets[row['split']].append({
                'prompt_id': row['id'],
                'seed': seed,
                'split': row['split'],
                'category': row.get('category'),
                'shard_index': index,
                'initial': initial,
                'target': target,
                'text': text,
                'delta': (target - initial).reshape(-1).float(),
            })

    output.mkdir(parents=True)
    names = ('initial_latent', 'prompt_embedding', 'optimized_latent')
    file_hashes = {}
    metrics = {}
    for split, rows in buckets.items():
        if not rows:
            metrics[split] = {'n': 0}
            continue
        tensors = {
            'initial_latent': torch.cat([row['initial'] for row in rows], 0).contiguous(),
            'prompt_embedding': torch.cat([row['text'] for row in rows], 0).contiguous(),
            'optimized_latent': torch.cat([row['target'] for row in rows], 0).contiguous(),
        }
        if any(not torch.isfinite(value).all() or value.dtype != torch.float32 for value in tensors.values()):
            raise ValueError(f'{split} tensors must be finite float32')
        path = output / f'{split}.safetensors'
        save_file({name: tensors[name] for name in names}, str(path))
        file_hashes[split] = _sha256(path)
        identity = torch.mean((tensors['initial_latent'] - tensors['optimized_latent']) ** 2)
        by_cat = {}
        for category in sorted({row['category'] for row in rows}):
            idx = [i for i, row in enumerate(rows) if row['category'] == category]
            chosen = torch.tensor(idx)
            by_cat[category] = {
                'n': len(idx),
                'identity_mse': float(torch.mean((tensors['initial_latent'][chosen] - tensors['optimized_latent'][chosen]) ** 2)),
            }
        metrics[split] = {
            'n': len(rows),
            'shapes': {name: list(tensors[name].shape) for name in names},
            'identity_mse': float(identity),
            'by_category': by_cat,
            'within_prompt_delta_cosine': _mean_cosine(rows, True),
            'across_prompt_delta_cosine': _mean_cosine(rows, False),
        }

    summary = {
        'schema': 'mapper-partial-teacher-export-v1',
        'not_a_promotion_export': True,
        'held_out_vqa': False,
        'reason': 'exploratory expscale teacher stopped on cooperative_deadline; validation pairs are incomplete',
        'manifest_sha256': manifest_sha,
        'shard_count': shard_count,
        'files': file_hashes,
        'present': {split: metrics[split]['n'] for split in metrics},
        'missing_n': len(missing),
        'missing': missing,
        'metrics': metrics,
        'rows': [{k: row[k] for k in ('prompt_id', 'seed', 'split', 'category', 'shard_index')}
                 for rows in buckets.values() for row in rows],
    }
    (output / 'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')
    print(json.dumps({k: summary[k] for k in summary if k not in ('missing', 'rows')}, indent=2))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--shard-count', type=int, default=2)
    parser.add_argument('--shard', action='append', nargs=2, metavar=('INDEX', 'DATASET'), required=True)
    args = parser.parse_args()
    shards = [(Path(path), int(index)) for index, path in args.shard]
    export(shards, args.output, args.shard_count)


if __name__ == '__main__':
    main()
