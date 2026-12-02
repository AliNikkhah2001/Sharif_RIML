"""Independent synthetic-only Path 1 tests; no claims about model quality."""
import base64
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest
import torch
from safetensors.torch import save_file

from src import mapper_sweep, path1_routing, token_routing


@pytest.fixture
def fixture_data(tmp_path):
    torch.set_num_threads(1)
    root = tmp_path / 'export'; root.mkdir()
    side = tmp_path / 'side'; side.mkdir()
    rows = [dict(id='a', text='red cube', split='train', group_id='a', noise_seeds=['1', '2']),
            dict(id='b', text='blue ball', split='validation', group_id='b', noise_seeds=['3'])]
    hashes, side_hashes = {}, {}
    for split, count in [('train', 2), ('validation', 1)]:
        z = torch.zeros(count, 2, 4, 4)
        file = root / f'{split}.safetensors'
        save_file(dict(initial_latent=z, optimized_latent=z + 0.2, prompt_embedding=torch.ones(count, 3)), str(file))
        hashes[split] = mapper_sweep.digest(file)
        file = side / f'{split}.safetensors'
        save_file(dict(tokens=torch.randn(count, 4, 6), mask=torch.tensor([[True, True, False, False]] * count)), str(file))
        side_hashes[split] = mapper_sweep.digest(file)
    mapper_sweep.write_json(root / 'manifest.json', dict(schema='mapper-synthetic-fixture-v1', prompts=rows, files=hashes))
    _, provenance = mapper_sweep.load_fixture(root)
    mapper_sweep.write_json(side / 'manifest.json', dict(schema='mapper-token-sidecar-v1', mode='synthetic-fixture',
                                                        provenance=provenance, files=side_hashes))
    config = dict(schema='path1-routing-v1', status='fixture', base_model=dict(kind='m1', channels=2, text_dim=3, width=4),
                  token_dim=6, heads=2, training=dict(batch_size=2, seed=7), epochs=1,
                  eval_seed=8, sample_steps=1, wall_seconds_cap=60)
    data, provenance = token_routing.load_sidecar(root, side, mode='synthetic-fixture')
    return root, side, config, data, provenance


def test_plan_profiles_and_four_independent_runs(fixture_data, tmp_path):
    _, _, config, data, provenance = fixture_data
    matrix = path1_routing.plan(config, data, provenance)
    assert [mapper_sweep.trial_spec(matrix, i)[1].routing_blocks for i in range(3)] == [0, 1, 2]
    control = path1_routing.control_matrix(matrix)
    assert control['trials'][0]['model']['no_prompt'] is True
    assert control['trials'][0]['training'] == matrix['trials'][0]['training']
    for index in range(3):
        prof = path1_routing.profile(matrix, data, index, 'cpu')
        assert prof['parameters'] > 0 and prof['peak_allocated_bytes'] is None
        use = {s: v if index else v[:3] for s, v in data.items()}
        result = mapper_sweep.run_trial(matrix, index, use, provenance, tmp_path / f'run{index}', tensorboard='off')
        assert result['status'] == 'complete'
    result = mapper_sweep.run_trial(control, 0, {s: v[:3] for s, v in data.items()}, provenance, tmp_path / 'control', tensorboard='off')
    assert result['status'] == 'complete'
    wrong = dict(config, token_dim=5)
    with pytest.raises(ValueError, match='dimensions'):
        path1_routing.plan(wrong, data, provenance)


def test_staging_structure_integrity_and_offline(fixture_data, tmp_path):
    _, _, config, data, provenance = fixture_data
    matrix = path1_routing.plan(config, data, provenance)
    matrix_path = tmp_path / 'matrix.json'; mapper_sweep.write_json(matrix_path, matrix)
    common = dict(owner='user', run_tag='path1', export_source='user/export', export_mount='/kaggle/input/export',
                  auxiliary_source='user/side', auxiliary_mount='/kaggle/input/side', watchdog_seconds=120)
    for kind in ('trial', 'control', 'profile'):
        dest = tmp_path / kind
        hashes = path1_routing.stage(dest, kind=kind, matrix_path=str(matrix_path), trial=1 if kind != 'control' else None, **common)
        nb = json.loads((dest / 'token_trial.ipynb').read_text())
        meta = json.loads((dest / 'kernel-metadata.json').read_text())
        assert meta['enable_gpu'] and not meta['enable_internet']
        env = {}; exec(''.join(nb['cells'][1]['source']), env)
        for name, entry in env['FILES'].items():
            assert hashlib.sha256(base64.b64decode(entry['data'])).hexdigest() == hashes[name]
        run = ''.join(nb['cells'][2]['source'])
        assert 'torch.cuda.is_available()' in run and 'HF_HUB_OFFLINE' in run
        assert ('src.mapper_sweep' if kind == 'control' else 'src.path1_routing' if kind == 'profile' else 'src.token_routing') in run
        if kind == 'control':
            control = json.loads(base64.b64decode(env['FILES']['matrix.json']['data']))
            assert control['trials'][0]['model']['no_prompt']
    with pytest.raises(ValueError, match='mount'):
        path1_routing.stage(tmp_path / 'bad', kind='sidecar', **{**common, 'export_mount': '/tmp/export'})


def test_profile_cli_and_tampering(fixture_data, tmp_path):
    root, side, config, _, _ = fixture_data
    cfg = tmp_path / 'config.json'; mapper_sweep.write_json(cfg, config)
    output = tmp_path / 'profile.json'
    cmd = [sys.executable, '-m', 'src.path1_routing', 'profile', '--data', str(root), '--sidecar', str(side),
           '--mode', 'synthetic-fixture', '--config', str(cfg), '--output', str(output), '--trial', '1', '--device', 'cpu']
    subprocess.run(cmd, check=True, env={**os.environ, 'OMP_NUM_THREADS': '1'}, timeout=60)
    assert json.loads(output.read_text())['provenance']['kind'] == 'synthetic_fixture_not_research'
    with (side / 'train.safetensors').open('ab') as f: f.write(b'tamper')
    with pytest.raises(ValueError, match='hash mismatch'):
        token_routing.load_sidecar(root, side, mode='synthetic-fixture')
