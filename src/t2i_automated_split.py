"""Outcome-blind automated split alternative; not an exhaustive review receipt.

Full-source lexical components include unselected bridges. Embedding edges are
blocked across selected splits, but may bridge indirectly through unselected
rows. Similarity is a heuristic, not an oracle.
No image or model outcome is an input. The public benchmark and prior test text
are exposed; this program does not provide a sealed holdout or human review.

Example: python -m src.t2i_automated_split --source /path/to/source \
  --model /path/to/pinned/model/snapshot --output /path/to/new.json --seed 2026
The model must be a local all-MiniLM-L6-v2 snapshot. No network calls are made.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from . import t2i_prompt_manifest as base

SCHEMA = "t2i-automated-bounded-design-v1"
MODEL_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
MODEL_FILES = ("config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json",
               "special_tokens_map.json", "vocab.txt", "modules.json", "1_Pooling/config.json",
               "sentence_bert_config.json")
# Fixed before generating this alternative, not fitted to model outcomes.
THRESHOLD = 0.90


def canonical(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def semantic_groups(rows, vectors):
    """Union entire-source lexical components and all cosine >= 0.90 edges."""
    vectors = np.asarray(vectors, dtype=np.float64)
    if vectors.ndim != 2 or len(vectors) != len(rows) or not np.isfinite(vectors).all():
        raise ValueError("invalid embedding matrix")
    norms = np.linalg.norm(vectors, axis=1)
    if np.any(norms == 0):
        raise ValueError("zero embedding")
    vectors = vectors / norms[:, None]
    parent = list(range(len(rows)))
    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    def union(i, j):
        x, y = find(i), find(j)
        if x != y:
            parent[max(x, y)] = min(x, y)
    indices = {row["id"]: i for i, row in enumerate(rows)}
    if len(indices) != len(rows):
        raise ValueError("duplicate source IDs")
    lexical = base.group_prompts(rows)
    for group in lexical:
        for r in group[1:]:
            union(indices[group[0]["id"]], indices[r["id"]])
    # Blocks limit peak memory; scan every unique source pair, not only selected.
    edge_count = 0
    for start in range(0, len(rows), 128):
        sim = vectors[start:start + 128] @ vectors.T
        for local, values in enumerate(sim):
            i = start + local
            hits = np.flatnonzero(values[i + 1:] >= THRESHOLD) + i + 1
            edge_count += len(hits)
            for j in hits:
                union(i, int(j))
    grouped = defaultdict(list)
    for i, row in enumerate(rows):
        grouped[find(i)].append(row)
    groups = sorted((sorted(g, key=lambda r: r["id"]) for g in grouped.values()), key=lambda g: g[0]["id"])
    return groups, vectors, {"lexical_components": len(lexical), "semantic_edges": edge_count,
                              "combined_components": len(groups)}


def choose(groups, rows, vectors, seed, attempts=300):
    # All lexical components include unselected source bridges. Select at most
    # one prompt per component, including mixed upstream source components.
    # Semantic edges are enforced directly between selected prompts only.
    idx = {r["id"]: i for i, r in enumerate(rows)}
    component = {r["id"]: gi for gi, g in enumerate(groups) for r in g}
    eligible = groups
    selected = None
    for attempt in range(attempts):
        remaining = {s: dict.fromkeys(base.CATEGORIES, 30 if s == "train" else 5) for s in base.SPLITS}
        allocated = {s: [] for s in base.SPLITS}
        selected_indices = {s: [] for s in base.SPLITS}
        assigned_components = {}
        for source in ("val", "train"):
            candidates = [[r for r in g if r["source_split"] == source] for g in eligible]
            candidates = [g for g in candidates if g]
            for g in sorted(candidates, key=lambda g: base.rank(seed, f"automated:{source}:{attempt}", g[0]["id"])):
                # Select at most one row per lexical component, avoiding giant
                # source components dominating the quota while retaining grouping.
                g = [min(g, key=lambda r: base.rank(seed, f"row:{source}:{attempt}", r["id"]))]
                counts = Counter(r["category"] for r in g)
                if component[g[0]["id"]] in assigned_components:
                    continue
                options = ("train",) if source == "train" else ("validation", "test")
                choices = []
                for s in options:
                    if not all(counts[c] <= remaining[s][c] for c in base.CATEGORIES):
                        continue
                    other = [i for t in base.SPLITS if t != s for i in selected_indices[t]]
                    if other and np.any(vectors[[idx[g[0]["id"]]]] @ vectors[other].T >= THRESHOLD):
                        continue
                    choices.append(s)
                if choices:
                    s = min(choices, key=lambda s: base.rank(seed, f"automated-assignment:{attempt}:{s}", g[0]["id"]))
                    allocated[s].append(g)
                    selected_indices[s].append(idx[g[0]["id"]])
                    assigned_components[component[g[0]["id"]]] = s
                    for c in base.CATEGORIES:
                        remaining[s][c] -= counts[c]
        if all(not any(v.values()) for v in remaining.values()):
            selected = allocated
            break
    if selected is None:
        raise ValueError("bounded allocation failed; not proof of infeasibility")
    records = []
    for split in base.SPLITS:
        for group in selected[split]:
            full_group = groups[component[group[0]["id"]]]
            group_id = base.sha("\n".join(r["id"] for r in full_group).encode())
            for row in group:
                seeds = [str(int(base.rank(seed, f"initial-noise:{i}", row["id"])[:16], 16)) for i in range(12)]
                records.append(dict(row, group_id=group_id, split=split, noise_seeds=seeds))
    records.sort(key=lambda r: (base.SPLITS.index(r["split"]), r["category"], r["id"]))
    base.validate_manifest(records)
    return records


def audit(rows, records, groups, vectors, info):
    by_id = {r["id"]: i for i, r in enumerate(rows)}
    membership = {r["id"]: gi for gi, group in enumerate(groups) for r in group}
    group_splits = defaultdict(set)
    for r in records:
        group_splits[membership[r["id"]]].add(r["split"])
    if any(len(s) > 1 for s in group_splits.values()):
        raise ValueError("cross-split lexical/semantic component")
    top = []
    for i, a in enumerate(records):
        for b in records[i + 1:]:
            if a["split"] != b["split"]:
                sim = float(vectors[by_id[a["id"]]] @ vectors[by_id[b["id"]]])
                if sim >= THRESHOLD:
                    raise ValueError("cross-split semantic edge")
                top.append({"ids": [a["id"], b["id"]], "splits": [a["split"], b["split"]], "cosine": round(sim, 6)})
    top.sort(key=lambda x: (-x["cosine"], x["ids"]))
    return {**info, "selected_cross_split_pairs": len(top), "highest_cross_split_cosine": top[0]["cosine"],
            "top_30_cross_split_pairs": top[:30],
            "selected_groups_by_split_category": {s: {c: len({r["group_id"] for r in records if r["split"] == s and r["category"] == c}) for c in base.CATEGORIES} for s in base.SPLITS},
            "source_statistics": {"source_rows": len(rows), "selected_rows": len(records),
                                  "lexical_component_size_histogram": dict(sorted(Counter(len(g) for g in groups).items())),
                                  "selected_from_mixed_source_components": sum(len({x["source_split"] for x in groups[membership[r["id"]]]}) > 1 for r in records)},  
            "limitations": ["Embedding similarity is imperfect and may miss paraphrases, attribute swaps and semantic bridges below threshold.",
                "Full-source semantic components span selected splits through unselected rows; semantic bridging is not prevented.",
                "No human review, semantic ground truth, outcome-based tuning, protected custody, or sealed holdout is claimed.",
                "Public benchmark prompts and prior test text have been exposed; model pretraining exposure is unknown.",
                "Eligibility filtering and transitive grouping can severely bias the selected subset; seeds are not independent prompts.",
                "Results target this selected subset, not the full benchmark. Threshold choice is heuristic, not calibrated recall."]}


def build(source, model_path, seed):
    if type(seed) is not int or not 0 <= seed <= base.MAX_U64:
        raise ValueError("seed must be uint64")
    import torch
    import sentence_transformers
    from sentence_transformers import SentenceTransformer
    torch.set_num_threads(1)
    rows, provenance = base.load_sources(Path(source))
    model_path = Path(model_path)
    if model_path.name != MODEL_REVISION:
        raise ValueError("expected pinned model snapshot directory")
    hashes = {f: hashlib.sha256((model_path / f).read_bytes()).hexdigest() for f in MODEL_FILES}
    model = SentenceTransformer(str(model_path), device="cpu", local_files_only=True)
    embedding = model.encode([r["text"] for r in rows], batch_size=64, show_progress_bar=False,
                             convert_to_numpy=True, normalize_embeddings=False)
    semantic, vectors, info = semantic_groups(rows, embedding)
    groups = base.group_prompts(rows)
    records = choose(groups, rows, vectors, seed)
    semantic_membership = {r["id"]: i for i, g in enumerate(semantic) for r in g}
    semantic_splits = defaultdict(set)
    for record in records:
        semantic_splits[semantic_membership[record["id"]]].add(record["split"])
    info["semantic_components_spanning_selected_splits"] = sum(len(x) > 1 for x in semantic_splits.values())
    info["semantic_bridges_warning"] = "Combined full-source semantic components may span splits via unselected rows; see count."
    result = {"schema": SCHEMA, "status": "AUTOMATED_BOUNDED_DESIGN_NOT_EXHAUSTIVE_REVIEW",
              "source": provenance, "selection_seed": str(seed), "selection_attempt_limit": 300,
              "semantic_model": {"repository": "sentence-transformers/all-MiniLM-L6-v2", "revision": MODEL_REVISION,
                                 "files_sha256": hashes, "threshold_cosine": THRESHOLD,
                                 "python": platform.python_version(), "numpy": np.__version__,
                                 "torch": torch.__version__, "sentence_transformers": sentence_transformers.__version__,
                                 "device": "cpu", "threads": 1, "batch_size": 64},
              "counts": {s: {c: sum(r["split"] == s and r["category"] == c for r in records) for c in base.CATEGORIES} for s in base.SPLITS},
              "prompts": records, "audit": audit(rows, records, groups, vectors, info)}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    result = build(args.source, args.model, args.seed)
    with open(args.output, "x", encoding="utf-8") as out:
        json.dump(result, out, ensure_ascii=False, indent=2)
        out.write("\n")
    print("Automated alternative written; no exhaustive review or sealed holdout claimed.")


if __name__ == "__main__":
    main()
