"""Synthetic tests for reproducible per-example mapper sampling."""
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from mapper_sampling import derive_sample_seed, map_individually
from production_mappers import MapperConfig, create_mapper


@pytest.mark.parametrize("kind", ["m1", "m2", "m3"])
def test_sampling_order_and_chunk_invariant(kind):
    old_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        model = create_mapper(MapperConfig(kind, 2, 3, width=4, diffusion_steps=8), 19).eval()
        gen = torch.Generator().manual_seed(22)
        z = torch.randn((3, 2, 4, 4), generator=gen)
        text = torch.randn((3, 3), generator=gen)
        ids = ["prompt-1:seed-0", "prompt-1:seed-1", "prompt-2:seed-0"]
        kwargs = {"master_seed": 125, "stream": "test-mapper", "sample_steps": 4}
        full, seeds = map_individually(model, z, text, ids, **kwargs)
        order = [2, 0, 1]
        reordered, rseeds = map_individually(model, z[order], text[order], [ids[i] for i in order], **kwargs)
        assert torch.equal(reordered, full[order])
        assert rseeds == [seeds[i] for i in order]
        chunks = [map_individually(model, z[i:i+1], text[i:i+1], ids[i:i+1], **kwargs)[0] for i in range(3)]
        assert torch.equal(torch.cat(chunks), full)
        assert len(set(seeds)) == len(seeds)
        with pytest.raises(ValueError, match="unique"):
            map_individually(model, z, text, [ids[0]] * 3, **kwargs)
        model.train()
        with pytest.raises(ValueError, match="eval mode"):
            map_individually(model, z, text, ids, **kwargs)
    finally:
        torch.set_num_threads(old_threads)


def test_stable_seed_separates_fields_and_streams():
    assert derive_sample_seed(9, "a", "b") == derive_sample_seed(9, "a", "b")
    assert derive_sample_seed(9, "a", "bc") != derive_sample_seed(9, "ab", "c")
    assert derive_sample_seed(9, "a", "b") != derive_sample_seed(9, "b", "b")
    with pytest.raises(ValueError):
        derive_sample_seed(9, "", "b")
