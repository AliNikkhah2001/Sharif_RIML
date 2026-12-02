import hashlib
import json

import pytest
import torch

from src import export_teacher_mapper as exporter, mapper_sweep, real_teacher_dataset as teacher
from src.reno_teacher import REWARD_WEIGHTS, run_trajectory


def test_real_export_preserves_manifest_order_and_never_opens_test(tmp_path):
    rows = [
        {'id': 'train', 'text': 'red cube', 'split': 'train', 'group_id': 'a', 'noise_seeds': ['9', '1']},
        {'id': 'validation', 'text': 'blue ball', 'split': 'validation', 'group_id': 'b', 'noise_seeds': ['4']},
        {'id': 'test', 'text': 'green cone', 'split': 'test', 'group_id': 'c', 'noise_seeds': ['7']},
    ]
    manifest = {'schema': 'fixture', 'prompts': rows, 'source': {'revision': 'fixture'}}
    root = tmp_path / 'data'
    (root / 'records').mkdir(parents=True)
    raw = json.dumps(manifest).encode()
    (root / 'manifest.json').write_bytes(raw)
    provenance = {'manifest_raw_sha256': hashlib.sha256(raw).hexdigest(),
                  'model_revisions': {'sd_turbo': 'fixture'}, 'settings': {'embedding': 'fixture'}}
    (root / 'provenance.json').write_text(json.dumps(provenance))
    rewards = {name: (lambda image, prompt: (image ** 2).mean()) for name, _ in REWARD_WEIGHTS}
    for row in rows[:2]:
        for seed in row['noise_seeds']:
            z = torch.full((1, 1, 2, 2), float(seed))
            result = run_trajectory(z, row['text'], lambda x, prompt: x * 0.1, lambda x: x, rewards)
            teacher.create_record(root / 'records', manifest, (row['id'], seed), result, torch.ones(1, 3), provenance)
    output = tmp_path / 'export'
    result = exporter.export(root, output)
    data, meta = mapper_sweep.load_real_export(output)
    assert data['train'][0][:, 0, 0, 0].tolist() == [9., 1.]
    assert [r['id'] for r in result['prompts']] == ['train', 'validation']
    assert meta['kind'] == 'real_teacher_export_supplier_declared'
    declared_teacher = result['provenance']['teacher']
    assert declared_teacher['revision'] == 'not recorded in teacher provenance'
    assert declared_teacher['expected_revision'] == exporter.RENO_COMMIT
    assert 'does not record' in declared_teacher['revision_limitation']
    (root / 'records' / teacher.key_name(('validation', '4'))).unlink()
    with pytest.raises(ValueError, match='missing'):
        exporter.export(root, tmp_path / 'missing')
