"""Export completed teacher records for mapper training, excluding test rows.

This is an integrity-preserving format conversion, not evidence of teacher
correctness, independent split review, or semantic isolation. It requires every
train and validation pair in the manifest and preserves the manifest seed order.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch
from safetensors.torch import save_file

from . import real_teacher_dataset as teacher
from . import mapper_sweep
from .reno_teacher import RENO_COMMIT


def export(dataset, output):
    root, dest = Path(dataset), Path(output)
    manifest_raw = (root / 'manifest.json').read_bytes()
    manifest = teacher.td._parse(manifest_raw)
    provenance = teacher.td._parse((root / 'provenance.json').read_bytes())
    if provenance.get('manifest_raw_sha256') != hashlib.sha256(manifest_raw).hexdigest():
        raise ValueError('teacher provenance manifest hash mismatch')
    teacher.td.expected_records(manifest)
    rows = [r for r in manifest['prompts'] if r['split'] in ('train', 'validation')]
    settings, revisions = provenance.get('settings', {}), provenance.get('model_revisions', {})
    if not settings or not revisions.get('sd_turbo'):
        raise ValueError('teacher settings and SD-Turbo revision required')
    dest.mkdir(parents=True, exist_ok=False)
    file_hashes, record_hashes = {}, {}
    for split in ('train', 'validation'):
        examples = []
        for row in (r for r in rows if r['split'] == split):
            for seed in row['noise_seeds']:
                key = (row['id'], seed)
                path = root / 'records' / teacher.key_name(key)
                if path.is_symlink() or not path.is_file():
                    raise ValueError(f'missing or unsafe teacher record {key}')
                before = hashlib.sha256(path.read_bytes()).hexdigest()
                tensors, _ = teacher.read_record(path, manifest, key, provenance)
                if hashlib.sha256(path.read_bytes()).hexdigest() != before:
                    raise ValueError('record changed during export')
                record_hashes[path.name] = before
                examples.append(tensors)
        if not examples:
            raise ValueError(f'empty {split} split')
        names = ('initial_latent', 'prompt_embedding', 'optimized_latent')
        tensors = {name: torch.cat([sample[name] for sample in examples], dim=0).contiguous() for name in names}
        path = dest / f'{split}.safetensors'
        save_file(tensors, str(path))
        file_hashes[split] = mapper_sweep.digest(path)
    declared = {
        'source': {'name': 'T2I-CompBench', 'revision': manifest.get('source', {}).get('revision', 'not recorded'),
                   'manifest_sha256': hashlib.sha256(manifest_raw).hexdigest()},
        'teacher': {'name': 'ReNO', 'revision': 'not recorded in teacher provenance',
                    'expected_revision': RENO_COMMIT,
                    'revision_limitation': 'Expected by this exporter; the teacher provenance does not record the verified checkout revision.',
                    'configuration': settings, 'model_revisions': revisions,
                    'teacher_provenance': provenance, 'record_sha256': record_hashes},
        'text_encoder': {'name': 'SD-Turbo CLIPTextModel', 'revision': revisions['sd_turbo'],
                         'pooling': settings.get('embedding', 'not recorded')},
        'split': {'design': str(manifest.get('schema', 'unrecorded')),
                  'limitations': 'Source-declared split; semantic review and holdout custody not established by export.'},
    }
    export_manifest = {'schema': 'mapper-real-export-v1', 'prompts': rows, 'files': file_hashes, 'provenance': declared}
    (dest / 'manifest.json').write_text(json.dumps(export_manifest, sort_keys=True, indent=2, allow_nan=False) + '\n')
    mapper_sweep.load_real_export(dest)
    return export_manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    export(args.dataset, args.output)


if __name__ == '__main__':
    main()
