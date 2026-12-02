"""Synthetic mechanics only; no test establishes semantic recall."""
import json
import os
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from src import t2i_automated_split as split
from src import t2i_prompt_manifest as base


def row(i, text):
    return {"id": str(i), "text": text}


def test_semantic_edges_transitive_via_unselected_row():
    rows = [row(0, "red apple"), row(1, "green pear"), row(2, "blue chair")]
    # A-B and B-C exceed .90 while A-C does not.
    theta = np.arccos(.94)
    vectors = np.array([[1, 0], [np.cos(theta), np.sin(theta)],
                        [np.cos(2 * theta), np.sin(2 * theta)]])
    groups, _, info = split.semantic_groups(rows, vectors)
    assert len(groups) == 1
    assert info["semantic_edges"] == 2


def test_lexical_and_semantic_edges_are_unioned():
    rows = [row(0, "a cubic dice and cylindrical flashlight"),
            row(1, "a cubic die and cylindrical flashlight"), row(2, "green pear")]
    groups, _, info = split.semantic_groups(rows, np.eye(3))
    assert sorted(len(g) for g in groups) == [1, 2]
    assert info["semantic_edges"] == 0


def test_reject_invalid_embeddings_and_duplicate_ids():
    rows = [row(0, "apple"), row(1, "pear")]
    for vectors in (np.zeros((2, 2)), np.array([[1, 0], [np.nan, 1]]), np.ones((1, 2))):
        with pytest.raises(ValueError):
            split.semantic_groups(rows, vectors)
    with pytest.raises(ValueError, match="duplicate"):
        split.semantic_groups([rows[0], rows[0]], np.eye(2))


def test_real_artifact_against_pinned_source_when_available():
    source = os.environ.get("T2I_SOURCE")
    if not source:
        pytest.skip("set T2I_SOURCE to pinned source for independent corpus audit")
    manifest = json.loads((Path(__file__).resolve().parents[1] / "artifacts/t2i_compbench_automated_bounded_2026.json").read_text())
    rows, provenance = base.load_sources(Path(source))
    records = manifest["prompts"]
    assert manifest["source"] == provenance
    assert Counter((r["split"], r["category"]) for r in records) == {(s, c): 30 if s == "train" else 5 for s in base.SPLITS for c in base.CATEGORIES}
    assert len(records) == len({r["id"] for r in records}) == 120
    assert len({base.normalize(r["text"]) for r in records}) == 120
    assert all(len(r["noise_seeds"]) == 12 for r in records)
    assert len({seed for r in records for seed in r["noise_seeds"]}) == 1440
    originals = {r["id"]: r for r in rows}
    groups = base.group_prompts(rows)
    member = {r["id"]: i for i, g in enumerate(groups) for r in g}
    assert len({member[r["id"]] for r in records}) == 120
    for r in records:
        assert all(r[k] == v for k, v in originals[r["id"]].items())
        group = groups[member[r["id"]]]
        assert r["group_id"] == base.sha("\n".join(x["id"] for x in group).encode())
        assert r["source_split"] == ("train" if r["split"] == "train" else "val")
        assert r["noise_seeds"] == [str(int(base.rank(2026, f"initial-noise:{i}", r["id"])[:16], 16)) for i in range(12)]
    base.validate_manifest(records)


def test_real_cross_split_embedding_pairs_when_model_available():
    model_path = os.environ.get("T2I_SEMANTIC_MODEL")
    if not model_path:
        pytest.skip("set T2I_SEMANTIC_MODEL to local pinned snapshot")
    import torch
    from sentence_transformers import SentenceTransformer
    torch.set_num_threads(1)
    manifest = json.loads((Path(__file__).resolve().parents[1] / "artifacts/t2i_compbench_automated_bounded_2026.json").read_text())
    records = manifest["prompts"]
    model = SentenceTransformer(model_path, device="cpu", local_files_only=True)
    vectors = model.encode([r["text"] for r in records], batch_size=64, show_progress_bar=False).astype(np.float64)
    vectors /= np.linalg.norm(vectors, axis=1)[:, None]
    values = [float(vectors[i] @ vectors[j]) for i in range(120) for j in range(i + 1, 120)
              if records[i]["split"] != records[j]["split"]]
    assert len(values) == 2925
    assert max(values) < .90
    assert round(max(values), 6) == manifest["audit"]["highest_cross_split_cosine"]


def test_audit_rejects_shared_component():
    rows = [row(0, "apple"), row(1, "pear")]
    records = [dict(rows[0], split="train", category="color", group_id="x"),
               dict(rows[1], split="test", category="color", group_id="x")]
    with pytest.raises(ValueError, match="component"):
        split.audit(rows, records, [rows], np.eye(2), {})

