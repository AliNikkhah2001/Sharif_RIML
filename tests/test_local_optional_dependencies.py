"""Offline import and tiny-model checks for the optional local dependency groups.

These tests require the fid and semantic groups; they do not download weights,
evaluate FID, or establish compatibility with any remote environment.
"""
import importlib.util

import pytest
import torch


def require_package(name):
    if importlib.util.find_spec(name) is None:
        pytest.skip(f'optional package {name} not installed')


def test_fid_backend_imports():
    require_package('pytorch_fid')
    import pytorch_fid.fid_score as fid
    import pytorch_fid.inception as inception

    assert callable(fid.calculate_activation_statistics)
    assert callable(inception.InceptionV3)


def test_local_clip_text_model_forward():
    require_package('transformers')
    from transformers import CLIPTextConfig, CLIPTextModel

    config = CLIPTextConfig(vocab_size=16, hidden_size=8, intermediate_size=16,
                            num_hidden_layers=1, num_attention_heads=2,
                            max_position_embeddings=4, eos_token_id=2)
    model = CLIPTextModel(config).eval()
    with torch.no_grad():
        output = model(input_ids=torch.tensor([[1, 2, 0, 0]]),
                       attention_mask=torch.tensor([[1, 1, 0, 0]]))
    assert output.last_hidden_state.shape == (1, 4, 8)
    assert output.pooler_output.shape == (1, 8)
    assert torch.isfinite(output.last_hidden_state).all()


def test_sentence_transformers_import():
    require_package('sentence_transformers')
    from sentence_transformers import SentenceTransformer

    assert callable(SentenceTransformer)
