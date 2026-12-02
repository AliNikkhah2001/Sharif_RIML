"""Validation of the single approved automated bounded-design manifest.

This checks exact approved bytes and independently checks pinned source rows,
full-source lexical components and deterministic seeds. It does not rerun the
embedding audit, establish semantic isolation, or create a sealed holdout.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

try:
    from . import t2i_prompt_manifest as base
except ImportError:
    import t2i_prompt_manifest as base

SCHEMA = 't2i-automated-bounded-design-v1'
APPROVED_SHA256 = '0b7a10d74c1945b378c279ba88c13caca05399c0ede06feb93f4129607d32df1'
LIMITATIONS = (
    'Automated bounded design; not exhaustive semantic review or a sealed holdout.',
    'Public benchmark and prior test prompts have been exposed; pretraining exposure is unknown.',
    'Indirect semantic bridges through unselected rows remain; lexical grouping is heuristic.',
    'Strong selection filtering limits generalization; test and category samples are small.',
    'The recorded embedding audit is not recomputed during teacher generation.',
)


def require_approved_bytes(raw):
    """Reject even benign serialization changes to the approved artifact."""
    if not isinstance(raw, bytes) or hashlib.sha256(raw).hexdigest() != APPROVED_SHA256:
        raise ValueError('automated bounded manifest does not match approved SHA-256')


def validate_approved_bounded_manifest(raw, manifest, source_root):
    """Check exact approved bytes and independently audit source/lexical structure.

    ``manifest`` must be the strict JSON parsing of ``raw``. The caller must not
    substitute another object; parsing here ensures both values are bound.
    """
    require_approved_bytes(raw)
    # Use the shared strict parser: rejects duplicate keys and non-finite values.
    try:
        from .teacher_dataset import _parse
    except ImportError:
        from teacher_dataset import _parse
    if _parse(raw) != manifest:
        raise ValueError('manifest object does not match approved bytes')
    try:
        if manifest.get('schema') != SCHEMA or manifest.get('status') != 'AUTOMATED_BOUNDED_DESIGN_NOT_EXHAUSTIVE_REVIEW':
            raise ValueError('unsupported automated bounded manifest')
        if manifest.get('selection_seed') != '2026' or manifest.get('selection_attempt_limit') != 300:
            raise ValueError('unexpected selection seed or attempt limit')
        rows, provenance = base.load_sources(Path(source_root))
        if manifest.get('source') != provenance:
            raise ValueError('source provenance mismatch')
        records = manifest['prompts']
        if not isinstance(records, list):
            raise ValueError('invalid prompts')
        base.validate_manifest(records)
        expected_counts = {s: {c: 30 if s == 'train' else 5 for c in base.CATEGORIES} for s in base.SPLITS}
        if manifest.get('counts') != expected_counts:
            raise ValueError('manifest counts mismatch')
        originals = {r['id']: r for r in rows}
        membership = {}
        for group in base.group_prompts(rows):
            group_id = base.sha('\n'.join(r['id'] for r in group).encode())
            for row in group:
                membership[row['id']] = group_id
        selected_groups = set()
        for record in records:
            original = originals.get(record['id'])
            if original is None or any(type(record.get(k)) is not type(v) or record.get(k) != v for k, v in original.items()):
                raise ValueError('source row mismatch')
            group_id = membership[record['id']]
            if record['group_id'] != group_id:
                raise ValueError('full-source lexical group ID mismatch')
            if group_id in selected_groups:
                raise ValueError('multiple selections from full-source lexical component')
            selected_groups.add(group_id)
            seeds = [str(int(base.rank(2026, f'initial-noise:{i}', record['id'])[:16], 16)) for i in range(12)]
            if record['noise_seeds'] != seeds:
                raise ValueError('seed derivation mismatch')
    except (KeyError, TypeError, IndexError, AttributeError, OverflowError) as exc:
        raise ValueError(f'malformed automated bounded manifest: {exc}') from exc
