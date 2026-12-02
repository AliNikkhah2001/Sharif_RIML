"""Build a *draft* prompt-disjoint T2I-CompBench subset, on CPU only.

The lexical grouping is deliberately conservative but cannot detect all semantic
paraphrases. An independent review of all source prompts and cross-split pairs
is mandatory before using the output in any experiment.

Example:
  python src/t2i_prompt_manifest.py --source /path/to/pinned/T2I-CompBench \
      --output /path/to/draft_manifest.json --seed 2026

For an existing v2 manifest call validate_full_source_manifest(manifest, source_root)
with a trusted local pinned checkout. For candidate review of unselected source
prompts, call cross_split_candidates on source rows with a split field, e.g.
source_split; this reports weak signals only and is not a complete semantic audit.
Generated seed strings must be parsed as unsigned 64-bit values (BigInt in JS),
not JavaScript Number; compatibility with a particular generator is not implied.

Source: https://github.com/Karine-Huang/T2I-CompBench, pinned below. The
upstream repository has an MIT license (Copyright 2023 HKU); obtain its
License.txt alongside the source. This tool does not redistribute source files.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

REPOSITORY = "https://github.com/Karine-Huang/T2I-CompBench"
REVISION = "4aa404212eb5d06e5adbcd9cee696c750d0d25a5"
LICENSE_SHA256 = "905b2fb8de6611b855171c41985efc7a36698016c083f1b39485a6f9e9d4ae00"
CATEGORIES = ("color", "shape", "texture")
SPLITS = ("train", "validation", "test")
SOURCE_HASHES = {
    "color_train": "db5d3287027d453f8c977f0c7315f8a01a770f02f61fa54ae19406762982393f",
    "color_val": "1634259756dbc77d13093d907d414480080ec9790a8c97ad09efaea7b2534f2d",
    "shape_train": "451bdfccd330d4cf979d45664817be7959e89250b93d5c591cc562b858175a87",
    "shape_val": "37e1a276906c7ea9516cbd7ac8501be896006c0c17ca7344f260562834455bae",
    "texture_train": "4846315c5972f9e9cc82e4833099e8ec2c28b999ca77269512715f3f56bde54f",
    "texture_val": "fbb5363515b4a28009e360afaaaf389d2dd2289e50dbb0c6ef4ea0c7fe4f3d4f",
}
# The list is intentionally not a claim of complete linguistic coverage.
IGNORE = set("a an the and or of with on in at to by for is are a pair two one".split()) | set(
    "red blue green yellow brown black white orange pink purple gold golden silver gray grey "
    "round square circular triangular rectangular oval spherical cubic cylindrical conical "
    "pyramidal pentagonal diamond oblong teardrop tall short big small large long "
    "wooden wood metallic metal plastic glass rubber leather fabric fluffy fuzzy woolen "
    "stone marble ceramic cotton silk velvet smooth rough shiny striped dotted textured".split()
)


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def normalize(text: str) -> str:
    return " ".join(re.findall(r"[^\W_]+", unicodedata.normalize("NFKC", text).casefold(), re.UNICODE))


# Explicit, context-free English irregular forms. This is not a lemmatizer:
# ambiguous forms (e.g. "leaves") can be nouns or verbs and coverage is incomplete.
IRREGULAR_NOUNS = {
    "dice": "die", "men": "man", "women": "woman", "children": "child",
    "people": "person", "mice": "mouse", "geese": "goose", "teeth": "tooth",
    "feet": "foot", "oxen": "ox", "lice": "louse", "sheep": "sheep",
    "deer": "deer", "fish": "fish", "leaves": "leaf", "knives": "knife",
    "wolves": "wolf", "loaves": "loaf", "shelves": "shelf",
}
FUNCTION_WORDS = set("a an the and or of with on in at to by for is are a pair two one".split())
SCHEMA = "t2i-prompt-manifest-v2"
MAX_U64 = (1 << 64) - 1


def noun_form(word: str) -> str:
    """Normalize listed irregulars, then a limited trailing-s plural heuristic."""
    if word in IRREGULAR_NOUNS:
        return IRREGULAR_NOUNS[word]
    return word[:-1] if len(word) > 3 and word.endswith("s") and not word.endswith("ss") else word


def tokens(text: str) -> set[str]:
    return {noun_form(w) for w in normalize(text).split() if w not in IGNORE}


def template(text: str) -> tuple[str, ...]:
    """Coarse, order-sensitive scene skeleton, not proof of semantic similarity."""
    return tuple(w if w in FUNCTION_WORDS else "<attribute>" if w in IGNORE else "<object>"
                 for w in normalize(text).split())


def cross_split_candidates(rows: list[dict]) -> list[dict]:
    """Surface weak shared-object or template signals; these are not equivalences.

    Pairs with neither signal are omitted, not declared semantically isolated.
    An inverted index keeps full-source reporting practical.
    """
    ordered = sorted(rows, key=lambda r: r["id"])
    word_sets = [tokens(r["text"]) for r in ordered]
    templates = [template(r["text"]) for r in ordered]
    words_index, template_index = defaultdict(list), defaultdict(list)
    for i, (words, skeleton) in enumerate(zip(word_sets, templates)):
        for word in words:
            words_index[word].append(i)
        template_index[skeleton].append(i)
    pairs = set()
    for indices in itertools.chain(words_index.values(), template_index.values()):
        pairs.update((i, j) for i, j in itertools.combinations(indices, 2)
                     if ordered[i]["split"] != ordered[j]["split"])
    return [{"ids": [ordered[i]["id"], ordered[j]["id"]],
             "splits": [ordered[i]["split"], ordered[j]["split"]],
             "shared_content_tokens": sorted(word_sets[i] & word_sets[j]),
             "same_coarse_template": templates[i] == templates[j]}
            for i, j in sorted(pairs)]


def load_sources(root: Path) -> tuple[list[dict], dict]:
    rows, sources = [], {}
    license_path = root / "License.txt"
    try:
        license_bytes = license_path.read_bytes()
    except OSError as exc:
        raise ValueError(f"Cannot read upstream MIT license: {exc}") from exc
    if sha(license_bytes) != LICENSE_SHA256:
        raise ValueError("Upstream license SHA-256 mismatch")
    for category in CATEGORIES:
        for source_split in ("train", "val"):
            name = f"{category}_{source_split}"
            relative = f"examples/dataset/{name}.txt"
            try:
                content = (root / relative).read_bytes()
            except OSError as exc:
                raise ValueError(f"Cannot read {relative}: {exc}") from exc
            digest = sha(content)
            if digest != SOURCE_HASHES[name]:
                raise ValueError(f"SHA-256 mismatch for {relative}: {digest}")
            try:
                lines = content.decode("utf-8").splitlines()
            except UnicodeDecodeError as exc:
                raise ValueError(f"Invalid UTF-8 in {relative}") from exc
            if not lines or any(not line.strip() or not normalize(line) for line in lines):
                raise ValueError(f"Blank or non-text prompt in {relative}")
            sources[name] = {"path": relative, "sha256": digest, "line_count": len(lines),
                             "url": f"{REPOSITORY}/blob/{REVISION}/{relative}"}
            for number, text in enumerate(lines, 1):
                rows.append({"id": f"{name}:{number}", "category": category,
                             "source_split": source_split, "source_file": relative,
                             "source_line": number, "text": text,
                             "normalized_sha256": sha(normalize(text).encode("utf-8"))})
    return rows, {"repository": REPOSITORY, "revision": REVISION, "files": sources,
                  "license": "MIT; Copyright (c) 2023 HKU",
                  "license_url": f"{REPOSITORY}/blob/{REVISION}/License.txt",
                  "license_sha256": sha(license_bytes), "license_text": license_bytes.decode("utf-8")}


def group_prompts(rows: list[dict]) -> list[list[dict]]:
    """Connected components across ALL categories and source files.

    Links: normalized exact match, unordered word match (including swaps),
    or at least two shared non-attribute content tokens. One-token content
    sets are linked when that token is shared. Transitive closure prevents
    unselected bridge prompts from allowing leakage.
    """
    parent = list(range(len(rows)))
    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    def union(i: int, j: int) -> None:
        a, b = find(i), find(j)
        if a != b:
            parent[max(a, b)] = min(a, b)
    exact, bags, inverted = {}, {}, defaultdict(list)
    token_sets = []
    for i, row in enumerate(rows):
        norm = normalize(row["text"])
        bag = tuple(sorted(norm.split()))
        for key, lookup in ((norm, exact), (bag, bags)):
            if key in lookup:
                union(i, lookup[key])
            else:
                lookup[key] = i
        current = tokens(row["text"])
        token_sets.append(current)
        overlaps = Counter(j for word in current for j in inverted[word])
        for j, overlap in overlaps.items():
            if overlap >= 2 or (overlap == 1 and (len(current) == 1 or len(token_sets[j]) == 1)):
                union(i, j)
        for word in current:
            inverted[word].append(i)
    components = defaultdict(list)
    for i, row in enumerate(rows):
        components[find(i)].append(row)
    return sorted((sorted(g, key=lambda r: r["id"]) for g in components.values()),
                  key=lambda g: g[0]["id"])


def source_statistics(groups: list[list[dict]], records: list[dict]) -> dict:
    """Disjoint exclusions in precedence order, followed by eligible selection."""
    selected = {r["id"] for r in records}
    categories = defaultdict(lambda: {"groups": 0, "rows": 0})
    for group in groups:
        counts = Counter(r["category"] for r in group)
        if len({r["source_split"] for r in group}) > 1:
            reason = "mixed_train_val"
        elif len({r["normalized_sha256"] for r in group}) < len(group):
            reason = "internal_normalized_duplicate"
        elif any(counts[c] > (30 if group[0]["source_split"] == "train" else 5) for c in CATEGORIES):
            reason = "exceeds_split_category_target"
        elif all(r["id"] in selected for r in group):
            reason = "eligible_selected"
        elif not any(r["id"] in selected for r in group):
            reason = "eligible_not_selected"
        else:
            raise ValueError("Partial component selection")
        categories[reason]["groups"] += 1
        categories[reason]["rows"] += len(group)
    return {"classification_order": ["mixed_train_val", "internal_normalized_duplicate",
                                      "exceeds_split_category_target", "eligible_selected", "eligible_not_selected"],
            "component_classification": dict(sorted(categories.items())),
            "selected_by_source_file": dict(sorted(Counter(r["source_file"] for r in records).items())),
            "source_rows_by_file": dict(sorted(Counter(r["source_file"] for g in groups for r in g).items()))}


def rank(seed: int, stream: str, key: str) -> str:
    return sha(f"{SCHEMA}\0{seed}\0{stream}\0{key}".encode())


def choose_groups(groups: list[list[dict]], source_split: str, targets: dict[str, int],
                  seed: int, attempts: int = 300) -> list[list[dict]]:
    """Deterministic bounded search; failure is NOT proof of infeasibility."""
    eligible = [g for g in groups if all(r["source_split"] == source_split for r in g)
                and len({r["normalized_sha256"] for r in g}) == len(g)]
    sizes = {id(g): Counter(r["category"] for r in g) for g in eligible}
    eligible = [g for g in eligible if all(sizes[id(g)][c] <= targets[c] for c in CATEGORIES)]
    for attempt in range(attempts):
        remaining = targets.copy()
        chosen = []
        for group in sorted(eligible, key=lambda g: rank(seed, f"search:{source_split}:{attempt}", g[0]["id"])):
            counts = sizes[id(group)]
            if all(counts[c] <= remaining[c] for c in CATEGORIES):
                chosen.append(group)
                for c in CATEGORIES:
                    remaining[c] -= counts[c]
            if not any(remaining.values()):
                return chosen
    raise ValueError(f"Could not safely meet {source_split} targets {targets} after {attempts} "
                     "deterministic attempts; no manifest written (not proof of infeasibility).")


def build_manifest(rows: list[dict], provenance: dict, seed: int, attempts: int = 300) -> dict:
    if type(seed) is not int or not 0 <= seed <= MAX_U64:
        raise ValueError("Seed must be an unsigned 64-bit integer")
    if type(attempts) is not int or not 1 <= attempts <= 10000:
        raise ValueError("Attempt limit must be an integer from 1 to 10000")
    groups = group_prompts(rows)
    # A group spanning source files cannot obey strict train/held-out provenance.
    train = choose_groups(groups, "train", dict.fromkeys(CATEGORIES, 30), seed, attempts)
    # Select val and test jointly, assigning groups sequentially to both slots.
    held = [g for g in groups if all(r["source_split"] == "val" for r in g)
            and len({r["normalized_sha256"] for r in g}) == len(g)]
    selected = None
    for attempt in range(attempts):
        remaining = {s: dict.fromkeys(CATEGORIES, 5) for s in ("validation", "test")}
        allocated = {s: [] for s in remaining}
        for g in sorted(held, key=lambda g: rank(seed, f"held:{attempt}", g[0]["id"])):
            counts = Counter(r["category"] for r in g)
            choices = [s for s in remaining if all(counts[c] <= remaining[s][c] for c in CATEGORIES)]
            if choices:
                s = min(choices, key=lambda s: rank(seed, f"assignment:{attempt}:{s}", g[0]["id"]))
                allocated[s].append(g)
                for c in CATEGORIES:
                    remaining[s][c] -= counts[c]
            if all(not any(v.values()) for v in remaining.values()):
                selected = allocated
                break
        if selected is not None:
            break
    if selected is None:
        raise ValueError(f"Could not safely meet validation/test targets after {attempts} "
                         "deterministic attempts; no manifest written (not proof of infeasibility).")
    selected["train"] = train
    records = []
    for split in SPLITS:
        for group in selected[split]:
            group_id = sha("\n".join(r["id"] for r in group).encode())
            for row in group:
                record = dict(row, group_id=group_id, split=split)
                record["noise_seeds"] = [str(int(rank(seed, f"initial-noise:{i}", row["id"])[:16], 16))
                                         for i in range(12)]
                records.append(record)
    records.sort(key=lambda r: (SPLITS.index(r["split"]), r["category"], r["id"]))
    validate_manifest(records)
    return {"schema": SCHEMA, "status": "DRAFT_REQUIRES_INDEPENDENT_SEMANTIC_REVIEW",
            "warning": "Lexical grouping cannot guarantee paraphrase isolation. Human semantic review of all source prompts and cross-split relationships is required before use; seal test from tuning.",
            "source": provenance, "selection_seed": str(seed),
            "grouping": "connected components over all six source files; exact, unordered tokens, shared content tokens with documented irregular forms; mixed-source and internally duplicate groups excluded",
            "group_count_all_sources": len(groups), "selection_attempt_limit": attempts,
            "seed_policy": "decimal strings encoding unsigned 64-bit integers; first 64 bits of SHA-256 over v2 namespace, master seed, stream and prompt ID; 12 streams; record generator environment",
            "counts": {s: {c: sum(r["split"] == s and r["category"] == c for r in records)
                           for c in CATEGORIES} for s in SPLITS}, "prompts": records,
            "source_statistics": source_statistics(groups, records),
            "cross_split_candidates": cross_split_candidates(records)}


def validate_manifest(rows: list[dict]) -> None:
    """Selected-record structural checks only; NOT sufficient for provenance.

    Use validate_full_source_manifest before relying on any manifest.
    """
    counts = Counter((r["split"], r["category"]) for r in rows)
    expected = {(s, c): (30 if s == "train" else 5) for s in SPLITS for c in CATEGORIES}
    if counts != expected or len(rows) != 120:
        raise ValueError(f"Incorrect split/category counts: {counts}")
    ids, normalized, groups, seeds = set(), {}, {}, set()
    for group in group_prompts(rows):
        if len({r["split"] for r in group}) > 1:
            raise ValueError("Cross-split lexical grouping leakage")
    for r in rows:
        if r["id"] in ids:
            raise ValueError("Duplicate source ID")
        ids.add(r["id"])
        if r["source_split"] != ("train" if r["split"] == "train" else "val"):
            raise ValueError("Source/split mismatch")
        if sha(normalize(r["text"]).encode("utf-8")) != r["normalized_sha256"]:
            raise ValueError("Prompt text/hash mismatch")
        if r["normalized_sha256"] in normalized:
            raise ValueError("Duplicate normalized prompt")
        normalized[r["normalized_sha256"]] = r["split"]
        if r["group_id"] in groups and groups[r["group_id"]] != r["split"]:
            raise ValueError("Cross-split group leakage")
        groups[r["group_id"]] = r["split"]
        if not isinstance(r["noise_seeds"], list) or len(r["noise_seeds"]) != 12:
            raise ValueError("Invalid per-prompt seed count")
        for seed in r["noise_seeds"]:
            if not isinstance(seed, str) or not re.fullmatch(r"0|[1-9][0-9]{0,19}", seed) or int(seed) > MAX_U64:
                raise ValueError("Invalid unsigned 64-bit decimal seed")
            if seed in seeds:
                raise ValueError("Seed collision across prompts")
            seeds.add(seed)


def validate_full_source_manifest(manifest: dict, source_root: Path) -> None:
    """Reload and hash all pinned files; reproduce the complete deterministic draft.

    This validates the exact source lines, full-source transitive components,
    metadata, group IDs, selection, seeds and report. It does not establish
    semantic isolation or replace human review. Never trust embedded provenance
    without the independently supplied pinned source directory.
    """
    try:
        if not isinstance(manifest, dict) or manifest.get("schema") != SCHEMA:
            raise ValueError("Unsupported manifest schema")
        seed = manifest["selection_seed"]
        if not isinstance(seed, str) or not re.fullmatch(r"0|[1-9][0-9]{0,19}", seed) or int(seed) > MAX_U64:
            raise ValueError("Invalid selection seed")
        rows, provenance = load_sources(source_root)
        if manifest.get("source") != provenance:
            raise ValueError("Source provenance mismatch")
        records = manifest["prompts"]
        if not isinstance(records, list):
            raise ValueError("Invalid prompts")
        validate_manifest(records)
        source_by_id = {row["id"]: row for row in rows}
        group_by_id = {}
        for group in group_prompts(rows):
            group_id = sha("\n".join(r["id"] for r in group).encode())
            for row in group:
                group_by_id[row["id"]] = group_id
        component_splits = {}
        for record in records:
            original = source_by_id.get(record["id"])
            if original is None or any(record.get(k) != v or type(record.get(k)) is not type(v)
                                       for k, v in original.items()):
                raise ValueError("Source row mismatch")
            if record["group_id"] != group_by_id[record["id"]]:
                raise ValueError("Full-source group ID mismatch")
            component_splits.setdefault(record["group_id"], set()).add(record["split"])
            if len(component_splits[record["group_id"]]) > 1:
                raise ValueError("Full-source cross-split component leakage")
            expected_seeds = [str(int(rank(int(seed), f"initial-noise:{i}", record["id"])[:16], 16))
                              for i in range(12)]
            if record["noise_seeds"] != expected_seeds:
                raise ValueError("Seed derivation mismatch")
        # Exact reconstruction additionally checks membership, metadata, ordering,
        # report completeness and all fields, rejecting additions or omissions.
        expected = build_manifest(rows, provenance, int(seed), manifest["selection_attempt_limit"])
        if json.dumps(manifest, sort_keys=True, ensure_ascii=False) != json.dumps(expected, sort_keys=True, ensure_ascii=False):
            raise ValueError("Manifest differs from deterministic full-source reconstruction")
    except (KeyError, TypeError, IndexError, AttributeError, OverflowError) as exc:
        raise ValueError(f"Malformed manifest: {exc}") from exc


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="local pinned upstream checkout")
    parser.add_argument("--output", type=Path, required=True, help="new manifest path (never overwritten)")
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args(argv)
    try:
        rows, provenance = load_sources(args.source)
        result = build_manifest(rows, provenance, args.seed)
        validate_full_source_manifest(result, args.source)
        # Exclusive creation prevents overwriting an earlier sealed manifest.
        with args.output.open("x", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
            f.write("\n")
    except (ValueError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    print(f"Wrote DRAFT {args.output}: {result['counts']}; independent semantic review required")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
