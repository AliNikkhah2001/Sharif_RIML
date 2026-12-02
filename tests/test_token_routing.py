"""Synthetic CPU-only interface checks; not experimental results."""
import json
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from src import mapper_sweep
from src.mapper_sampling import map_individually
from src.mapper_training import MapperTrainer, TrainingConfig, load_mapper
from src.production_mappers import MapperConfig, create_mapper
from src.token_routing import encode_sidecar, load_sidecar, shuffled_prompt_ids, stage_a_matrix, stage_b_predictions


@pytest.fixture(autouse=True)
def threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def data():
    g = torch.Generator().manual_seed(4)
    z = torch.randn(3, 2, 5, 7, generator=g)
    text = torch.randn(3, 3, generator=g)
    tokens = torch.randn(3, 4, 6, generator=g)
    mask = torch.tensor([[1, 1, 0, 0], [1, 0, 0, 0], [1, 1, 1, 0]], dtype=torch.bool)
    return z, text, z + .2, tokens, mask


def config(blocks=1):
    return MapperConfig('m1', 2, 3, width=4, token_dim=6, attention_heads=2, routing_blocks=blocks)


@pytest.mark.parametrize('blocks', [1, 2])
def test_attention_mask_shapes_conditioning_and_gradients(blocks):
    z, text, target, tokens, mask = data()
    model = create_mapper(config(blocks), seed=23)
    result = model.map(z, text, tokens=tokens, mask=mask)
    assert result.shape == z.shape and torch.isfinite(result).all()
    modified = tokens.clone()
    modified[~mask] += 1000
    assert torch.equal(result, model.map(z, text, tokens=modified, mask=mask))
    modified = tokens.clone()
    modified[mask] += 2
    assert not torch.allclose(result, model.map(z, text, tokens=modified, mask=mask))
    loss, _ = model.loss(z, text, target, generator=None, tokens=tokens, mask=mask)
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    with pytest.raises(ValueError, match='unmasked'):
        model.map(z, text, tokens=tokens, mask=torch.zeros_like(mask))
    with pytest.raises(ValueError, match='mask'):
        model.map(z, text, tokens=tokens, mask=mask.float())
    with pytest.raises(ValueError, match='tokens'):
        model.map(z, text, tokens=tokens[:, :, :3], mask=mask)


def test_training_resume_calibration_and_no_prompt(tmp_path):
    d = data()
    trainer = MapperTrainer(config(), TrainingConfig(batch_size=2, seed=32), d)
    trainer.train_step()
    path = tmp_path / 'model.pt'
    trainer.save(path)
    restored = MapperTrainer.load(path, d)
    assert trainer.train_step() == restored.train_step()
    assert trainer.evaluate_mse(d) == restored.evaluate_mse(d)
    model = load_mapper(path)
    z, text, _, tokens, mask = d
    predictions = stage_b_predictions(model, z, text, tokens=tokens, mask=mask)
    assert torch.equal(predictions[0], z)
    assert torch.equal(predictions[1], model.map(z, text, tokens=tokens, mask=mask))
    assert torch.allclose(predictions[1.5], z + 1.5 * (predictions[1] - z))
    with pytest.raises(ValueError, match='strength'):
        model.map(z, text, tokens=tokens, mask=mask, strength=float('nan'))
    unprompted = create_mapper(MapperConfig('m1', 2, 3, width=4, no_prompt=True)).eval()
    assert torch.equal(unprompted.map(z, text), unprompted.map(z, text + 100))
    assert model.map(z, text, tokens=tokens, mask=mask).shape == z.shape


def test_sampling_order_and_shuffle():
    z, text, _, tokens, mask = data()
    model = create_mapper(config()).eval()
    ids = ['a', 'b', 'c']
    out, seeds = map_individually(model, z, text, ids, master_seed=9, stream='val', tokens=tokens, mask=mask)
    perm = torch.tensor([2, 0, 1])
    other, seeds2 = map_individually(model, z[perm], text[perm], [ids[i] for i in perm], master_seed=9, stream='val', tokens=tokens[perm], mask=mask[perm])
    assert torch.equal(other, out[perm]) and seeds2 == [seeds[i] for i in perm]
    rows = [{'id': str(i), 'category': str(i // 3), 'split': 'validation'} for i in range(6)]
    mapping = shuffled_prompt_ids(rows, seed=1)
    assert mapping == shuffled_prompt_ids(rows[::-1], seed=1)
    assert all(k != v and int(k) // 3 == int(v) // 3 for k, v in mapping.items())
    with pytest.raises(ValueError):
        shuffled_prompt_ids(rows[:1], seed=1)


def test_stage_a_not_cartesian():
    m = stage_a_matrix({'kind': 'm1', 'channels': 2, 'text_dim': 3, 'width': 4},
                       {'batch_size': 2, 'seed': 1}, epochs=2, eval_seed=8,
                       sample_steps=1, wall_seconds_cap=60, token_dim=6, heads=2)
    assert len(m['trials']) == 3
    assert [t['model'].get('routing_blocks', 0) for t in m['trials']] == [0, 1, 2]
    assert all(t['training'] == m['trials'][0]['training'] for t in m['trials'])
    m['trials'][1]['training']['seed'] = 99
    assert m['trials'][0]['training']['seed'] == m['trials'][2]['training']['seed'] == 1


class FakeTokenizer:
    def __call__(self, text, **kwargs):
        return {'input_ids': torch.tensor([[1, 2, 0, 0]]), 'attention_mask': torch.tensor([[1, 1, 0, 0]])}


class FakeEncoder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(1))
        self.config = SimpleNamespace(use_attention_mask=True)

    def forward(self, input_ids, attention_mask=None):
        assert attention_mask is not None
        return SimpleNamespace(last_hidden_state=input_ids.float().unsqueeze(-1).expand(-1, -1, 6),
                               pooler_output=torch.ones(len(input_ids), 3))


def test_sidecar_roundtrip_and_hash_checks(tmp_path):
    root = tmp_path / 'data'
    root.mkdir()
    manifest = {'schema': 'mapper-synthetic-fixture-v1', 'prompts': [
        {'id': 'a', 'text': 'red car', 'split': 'train', 'group_id': 'a', 'noise_seeds': ['1', '2']},
        {'id': 'b', 'text': 'blue boat', 'split': 'validation', 'group_id': 'b', 'noise_seeds': ['3']}], 'files': {}}
    for split, n in [('train', 2), ('validation', 1)]:
        z = torch.zeros(n, 2, 5, 7)
        path = root / f'{split}.safetensors'
        save_file({'initial_latent': z, 'optimized_latent': z + 1, 'prompt_embedding': torch.ones(n, 3)}, str(path))
        manifest['files'][split] = mapper_sweep.digest(path)
    mapper_sweep.write_json(root / 'manifest.json', manifest)
    metadata = dict(tokenizer_revision='fixture', encoder_revision='fixture', pooling='pooler_output',
                    padding='max_length', truncation=True, max_length=4, special_tokens_policy='fixture')
    side = tmp_path / 'side'
    encode_sidecar(root, side, FakeTokenizer(), FakeEncoder(), metadata=metadata, mode='synthetic-fixture')
    datasets, provenance = load_sidecar(root, side, mode='synthetic-fixture')
    assert len(datasets['train']) == 5 and provenance['token_sidecar_sha256']
    assert torch.equal(datasets['train'][3][0], datasets['train'][3][1])
    trainer = MapperTrainer(config(), TrainingConfig(seed=7), datasets['train'])
    assert trainer.train_step()['loss'] >= 0
    matrix = stage_a_matrix({'kind': 'm1', 'channels': 2, 'text_dim': 3, 'width': 4},
                            {'batch_size': 2, 'seed': 7}, epochs=1, eval_seed=8,
                            sample_steps=1, wall_seconds_cap=60, token_dim=6, heads=2)
    for index in range(3):
        trial_data = {key: val[:3] if index == 0 else val for key, val in datasets.items()}
        run = mapper_sweep.run_trial(matrix, index, trial_data, provenance, tmp_path / f'run{index}')
        assert run['status'] == 'complete'
        assert 'token_routing.py' in mapper_sweep.read_json(tmp_path / f'run{index}' / 'config.json')['source_sha256']
    p = side / 'train.safetensors'
    p.write_bytes(p.read_bytes() + b'x')
    with pytest.raises(ValueError, match='hash mismatch'):
        load_sidecar(root, side, mode='synthetic-fixture')
