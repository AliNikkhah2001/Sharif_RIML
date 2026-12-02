"""Stable, per-example mapper sampling for paired evaluation.

This helper controls mapper randomness only; it does not establish the identity,
provenance or correctness of the supplied prompts and initial latents.
"""
from __future__ import annotations

import hashlib
import json

import torch


def derive_sample_seed(master_seed: int, stream: str, sample_id: str) -> int:
    """Derive a stable PyTorch-compatible seed from an explicit identity."""
    if not isinstance(master_seed, int) or isinstance(master_seed, bool):
        raise ValueError("master_seed must be an integer")
    if not isinstance(stream, str) or not stream or not isinstance(sample_id, str) or not sample_id:
        raise ValueError("stream and sample_id must be nonempty strings")
    encoded = json.dumps([master_seed, stream, sample_id], ensure_ascii=False,
                         separators=(",", ":")).encode("utf-8")
    return int.from_bytes(hashlib.sha256(encoded).digest()[:8], "big") & ((1 << 63) - 1)


@torch.no_grad()
def map_individually(model, z, text, sample_ids, *, master_seed: int,
                     stream: str, sample_steps: int = 4, prior_mean: bool = False,
                     tokens=None, mask=None, strength: float = 1.0):
    """Return mapped latents and seeds, invariant to order and chunk boundaries.

    Each sample ID must name a unique prompt/initial-noise pair, not just a
    prompt. Use distinct stream names for each independent sampling replicate;
    save these identities and seeds alongside predictions. GPU nondeterminism
    and differing library versions may still affect numerical results.
    """
    ids = list(sample_ids)
    if z.ndim != 4 or text.ndim != 2 or len(ids) != len(z) or len(text) != len(z):
        raise ValueError("inputs and sample_ids must have matching batch dimensions")
    if not ids or any(not isinstance(x, str) or not x for x in ids) or len(set(ids)) != len(ids):
        raise ValueError("sample_ids must be nonempty unique strings")
    if model.training:
        raise ValueError("model must be in eval mode")
    if (tokens is None) != (mask is None) or (tokens is not None and (len(tokens) != len(z) or len(mask) != len(z))):
        raise ValueError('token states and masks must match batch')
    seeds = [derive_sample_seed(master_seed, stream, sample_id) for sample_id in ids]
    predictions = []
    for index, seed in enumerate(seeds):
        generator = torch.Generator(device=z.device).manual_seed(seed)
        conditioning = ({'tokens': tokens[index:index + 1], 'mask': mask[index:index + 1]} if tokens is not None else {})
        if strength != 1.0:
            conditioning['strength'] = strength
        predictions.append(model.map(z[index:index + 1], text[index:index + 1],
                                     generator=generator, sample_steps=sample_steps,
                                     prior_mean=prior_mean, **conditioning))
    return torch.cat(predictions, dim=0), seeds
