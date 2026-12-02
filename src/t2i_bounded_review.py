"""Confidential, outcome-blind *design-only* bounded review task generator.

This is not a review, release mechanism, or substitute for the exhaustive gate.
No reviewer packet is produced: the result contains source IDs and task origins,
which expose selection, cross-split relationships and upstream provenance. Keep
it in a separately controlled custodian directory, never the tuning workspace.
It contains no prompt text or split labels, but this does NOT make it public-safe.
Independent aliasing, shuffled reviewer packets, custody and real human review
are not implemented. This generator reads no image, model or evaluation outcomes.

Run locally with --manifest, --source, --registration, --registration-sha256,
--output. The registration is a JSON object with exactly schema, manifest_sha256,
retrieval_seed and sampling_seed. Seeds are unsigned 64-bit decimal strings. The
expected registration hash must come from a separately trusted preregistration;
this tool cannot establish its timestamp, randomness, or independence. A randomly
chosen sampling seed committed before review is needed for probability claims.
The registration, candidate, algorithm/version and all attempts require external
preregistration and governance. Output is exclusively created with mode 0600 in
an existing, owner-only directory; this is not a complete access-control system.
"""
from __future__ import annotations

import argparse
import bisect
import hashlib
import itertools
import json
import os
import re
import stat
import sys
from collections import Counter
from pathlib import Path

try:
    from . import t2i_prompt_manifest as upstream
except ImportError:
    import t2i_prompt_manifest as upstream

SCHEMA = "t2i-bounded-review-design-v1"
REGISTRATION_SCHEMA = "t2i-bounded-review-registration-v1"
TOP_K = 20
SAMPLE_ADJACENT = 300
SAMPLE_RESIDUAL = 600


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")


def object_hash(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def _strict_json(raw):
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError("Duplicate JSON key")
            result[key] = value
        return result
    return json.loads(raw, object_pairs_hook=pairs, parse_constant=lambda x: (_ for _ in ()).throw(ValueError("Invalid JSON constant")))


def _seed(value):
    if not isinstance(value, str) or not re.fullmatch(r"0|[1-9][0-9]{0,19}", value) or int(value) > upstream.MAX_U64:
        raise ValueError("Seed must be an unsigned 64-bit decimal string")
    return value


def _digest(value):
    if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value):
        raise ValueError("Expected lowercase SHA-256")
    return value


def validate_registration(registration, manifest_hash):
    if not isinstance(registration, dict) or set(registration) != {"schema", "manifest_sha256", "retrieval_seed", "sampling_seed"}:
        raise ValueError("Invalid registration fields")
    if registration["schema"] != REGISTRATION_SCHEMA or _digest(registration["manifest_sha256"]) != _digest(manifest_hash):
        raise ValueError("Registration schema or candidate hash mismatch")
    _seed(registration["retrieval_seed"])
    _seed(registration["sampling_seed"])


def _pair(a, b):
    return (a, b) if a < b else (b, a)


def _features(text):
    norm = upstream.normalize(text)
    return norm, tuple(sorted(norm.split())), upstream.tokens(text), upstream.template(text)


def _prefix(a, b):
    return (int(a[0] == b[0]), int(a[1] == b[1]), len(a[2] & b[2]), int(a[3] == b[3]))


def _tie(seed, a, b):
    # Canonical JSON gives an unambiguous encoding of seed and sorted source IDs.
    return object_hash([seed, *_pair(a, b)])


def _ranked(anchor, candidates, features, seed, k):
    """Top k, descending first four keys, ascending SHA-256, then ID.

    A bounded sorted list avoids storing or hashing the entire 4.5m pair space.
    Full prefix counts are retained to report how often the cutoff splits ties.
    """
    best = []
    counts = Counter()
    for other in candidates:
        if other == anchor:
            continue
        prefix = _prefix(features[anchor], features[other])
        counts[prefix] += 1
        negative = tuple(-x for x in prefix)
        if len(best) == k and negative > best[-1][0]:
            continue
        entry = (negative, _tie(seed, anchor, other), other, prefix)
        bisect.insort(best, entry)
        if len(best) > k:
            best.pop()
    cutoff = best[-1][3] if best else None
    selected_at_cutoff = sum(entry[3] == cutoff for entry in best)
    return best, {"candidates": sum(counts.values()), "selected": len(best),
                  "zero_signal_selected": sum(entry[3] == (0, 0, 0, 0) for entry in best),
                  "cutoff_tie_candidates": counts[cutoff] if cutoff is not None else 0,
                  "cutoff_tie_selected": selected_at_cutoff,
                  "cutoff_tie_excluded": counts[cutoff] - selected_at_cutoff if cutoff is not None else 0}


class _Stream:
    """Counter-mode SHA-256 pseudorandom stream with unbiased integer mapping."""
    def __init__(self, seed, domain):
        self.seed, self.domain, self.counter = seed, domain, 0

    def below(self, n):
        if n <= 0 or n > 1 << 256:
            raise ValueError("Invalid random range")
        limit = (1 << 256) - ((1 << 256) % n)
        while True:
            raw = hashlib.sha256(canonical([SCHEMA, self.seed, self.domain, self.counter])).digest()
            self.counter += 1
            value = int.from_bytes(raw, "big")
            if value < limit:
                return value % n


def _sample_indices(n, k, seed, domain):
    """Floyd's SRSWOR algorithm; O(k), including small/empty populations."""
    stream, chosen = _Stream(seed, domain), set()
    for j in range(n - k, n):
        candidate = stream.below(j + 1)
        chosen.add(j if candidate in chosen else candidate)
    return sorted(chosen)


def _available_index(rank, excluded, total):
    """Translate a zero-based rank among non-excluded universe positions."""
    lo, hi = rank, min(total - 1, rank + len(excluded))
    while lo < hi:
        mid = (lo + hi) // 2
        if mid + 1 - bisect.bisect_right(excluded, mid) >= rank + 1:
            hi = mid
        else:
            lo = mid + 1
    return lo


class _Universe:
    """Index ordered S×U followed by the unordered U×U triangle, without materializing pairs."""
    def __init__(self, selected, unselected):
        self.selected, self.unselected = sorted(selected), sorted(unselected)
        self.sindex = {x: i for i, x in enumerate(self.selected)}
        self.uindex = {x: i for i, x in enumerate(self.unselected)}
        self.m = len(self.unselected)
        self.adjacent = len(self.selected) * self.m
        self.total = self.adjacent + self.m * (self.m - 1) // 2

    def _offset(self, i):
        return i * (2 * self.m - i - 1) // 2

    def index(self, pair):
        a, b = pair
        if a in self.sindex and b in self.uindex:
            return self.sindex[a] * self.m + self.uindex[b]
        if b in self.sindex and a in self.uindex:
            return self.sindex[b] * self.m + self.uindex[a]
        if a in self.uindex and b in self.uindex and a != b:
            i, j = sorted((self.uindex[a], self.uindex[b]))
            return self.adjacent + self._offset(i) + j - i - 1
        raise ValueError("Pair outside residual universe")

    def pair(self, index):
        if not 0 <= index < self.total:
            raise ValueError("Pair index outside universe")
        if index < self.adjacent:
            return _pair(self.selected[index // self.m], self.unselected[index % self.m])
        x = index - self.adjacent
        lo, hi = 0, self.m - 1
        while lo + 1 < hi:
            mid = (lo + hi) // 2
            if self._offset(mid) <= x:
                lo = mid
            else:
                hi = mid
        return (self.unselected[lo], self.unselected[lo + 1 + x - self._offset(lo)])


def _sample(universe, excluded, limit, target, seed, domain):
    excluded_indices = sorted(universe.index(p) for p in excluded if universe.index(p) < limit)
    population = limit - len(excluded_indices)
    n = min(target, population)
    sample = sorted(universe.pair(_available_index(i, excluded_indices, limit))
                    for i in _sample_indices(population, n, seed, domain))
    return sample, {"population_size": population, "requested": target, "actual": n,
                    "sampling_fraction_not_exact_inclusion_probability": {"numerator": n, "denominator": population} if population else None}


def _build(manifest, rows, manifest_hash, registration):
    """Pure mechanics for synthetic testing; production callers use generate()."""
    validate_registration(registration, manifest_hash)
    if not isinstance(rows, list) or not isinstance(manifest, dict) or not isinstance(manifest.get("prompts"), list):
        raise ValueError("Invalid rows or candidate")
    def row_check(r):
        return isinstance(r, dict) and isinstance(r.get("id"), str) and bool(r["id"]) and isinstance(r.get("text"), str) and bool(upstream.normalize(r["text"]))
    if not all(row_check(r) for r in rows) or not all(row_check(r) and r.get("split") in upstream.SPLITS for r in manifest["prompts"]):
        raise ValueError("Malformed prompt")
    by_id = {r["id"]: r for r in rows}
    selected = {r["id"]: r for r in manifest["prompts"]}
    if len(by_id) != len(rows) or len(selected) != len(manifest["prompts"]) or not selected.keys() <= by_id.keys():
        raise ValueError("Duplicate or missing source ID")
    if any(r["text"] != by_id[i]["text"] for i, r in selected.items()):
        raise ValueError("Selected source text mismatch")
    ids = sorted(selected)
    unselected = sorted(by_id.keys() - selected.keys())
    features = {i: _features(by_id[i]["text"]) for i in by_id}
    selected_pairs = sorted(_pair(a, b) for a, b in itertools.combinations(ids, 2) if selected[a]["split"] != selected[b]["split"])
    first, first_stats, endpoints = set(), [], set()
    for anchor in ids:
        best, stats = _ranked(anchor, unselected, features, registration["retrieval_seed"], TOP_K)
        first_stats.append(stats)
        for entry in best:
            first.add(_pair(anchor, entry[2]))
            endpoints.add(entry[2])
    second, second_stats = set(), []
    for anchor in sorted(endpoints):
        best, stats = _ranked(anchor, unselected, features, registration["retrieval_seed"], 1)
        second_stats.append(stats)
        second.update(_pair(anchor, entry[2]) for entry in best)
    queue = first | second
    # Hash before sampling, though external timestamping/commitment is not provided.
    queue_commitment = {"selected_cross_split_pairs": selected_pairs, "retrieved_pairs": sorted(queue)}
    queue_hash = object_hash(queue_commitment)
    universe = _Universe(ids, unselected)
    s1, info1 = _sample(universe, queue, universe.adjacent, SAMPLE_ADJACENT, registration["sampling_seed"], "selected-adjacent")
    s2, info2 = _sample(universe, queue | set(s1), universe.total, SAMPLE_RESIDUAL, registration["sampling_seed"], "remaining-after-adjacent")
    def summary(stats):
        return {"anchors": len(stats), "zero_signal_selections_before_dedup": sum(x["zero_signal_selected"] for x in stats),
                "anchors_cutoff_tie_excluded": sum(x["cutoff_tie_excluded"] > 0 for x in stats),
                "cutoff_tie_excluded_total": sum(x["cutoff_tie_excluded"] for x in stats),
                "anchors_fewer_than_target": sum(x["selected"] < (TOP_K if stats is first_stats else 1) for x in stats)}
    retrieval = {"first_hop": sorted(first), "second_hop": sorted(second)}
    result = {"schema": SCHEMA, "status": "DESIGN_ONLY_NO_REVIEWS_NO_RELEASE",
              "confidentiality": "CUSTODIAN ONLY: IDs and task origins disclose selected/cross-split relationships; no reviewer packet or protected custody is provided.",
              "manifest_sha256": manifest_hash, "registration": registration,
              "registration_canonical_sha256": object_hash(registration),
              "ranking": "descending exact normalized, word-bag, shared upstream.tokens count, equal upstream.template; ascending SHA256(canonical JSON [seed, sorted ID1, ID2]), then ID",
              "selected_cross_split_pairs": selected_pairs, "retrieval": retrieval,
              "retrieved_pairs": sorted(queue), "queue_commitment_sha256": queue_hash,
              "retrieval_counts": {"first_hop": summary(first_stats), "second_hop": summary(second_stats),
                                   "first_unique": len(first), "second_unique": len(second), "union_unique": len(queue)},
              "samples": {"selected_adjacent": {"pairs": s1, **info1}, "remaining": {"pairs": s2, **info2}},
              "pair_universe": {"selected": len(ids), "unselected": len(unselected),
                                "selected_unselected": universe.adjacent, "unselected_unselected": universe.total - universe.adjacent,
                                "queue_excluded": len(queue)},
              "sampling_interpretation": "The reported sampling fractions describe the committed queue and, for remaining, the realized first sample; they are not established exact inclusion probabilities. The 64-bit deterministic seed cannot represent every possible subset, so exact SRS and hypergeometric coverage are not guaranteed. Approximate probability interpretation requires independently random preregistered seeds and a cryptographic pseudorandom-stream assumption. The second sample targets the post-first-sample mixed universe, not an independent replicate or a uniform sample of the original residual population. Pair prevalence is not a bridge-path risk bound."}
    result["design_sha256"] = object_hash(result)
    return result


def generate(manifest_path, source_root, registration_path, registration_sha256):
    """Validate pinned source and exact candidate before generating confidential tasks."""
    expected = _digest(registration_sha256)
    registration_raw = Path(registration_path).read_bytes()
    if hashlib.sha256(registration_raw).hexdigest() != expected:
        raise ValueError("Registration hash mismatch")
    registration = _strict_json(registration_raw)
    manifest_raw = Path(manifest_path).read_bytes()
    mh = hashlib.sha256(manifest_raw).hexdigest()
    validate_registration(registration, mh)
    manifest = _strict_json(manifest_raw)
    upstream.validate_full_source_manifest(manifest, Path(source_root))
    rows, _ = upstream.load_sources(Path(source_root))
    result = _build(manifest, rows, mh, registration)
    result["registration_file_sha256"] = expected
    result["commitment_limitation"] = ("Queue hash is computed before sampling, but this program does not independently timestamp, publish or verify a prior queue commitment. External preregistration and custody are required.")
    result.pop("design_sha256")
    result["design_sha256"] = object_hash(result)
    return result


def _write_confidential(path, result):
    path = Path(path).absolute()
    parent = path.parent
    if parent.resolve() != parent:
        raise ValueError("Output directory must not contain symlinks")
    info = parent.stat()
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or stat.S_IMODE(info.st_mode) & 0o077:
        raise ValueError("Output directory must be owned by current user and inaccessible to group/others")
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(path, flags, 0o600)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(canonical(result) + b"\n")
    except BaseException:
        path.unlink(missing_ok=True)
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "source", "registration", "registration-sha256", "output"):
        parser.add_argument("--" + name, required=True)
    args = parser.parse_args(argv)
    try:
        result = generate(args.manifest, args.source, args.registration, args.registration_sha256)
        _write_confidential(args.output, result)
    except (ValueError, OSError, TypeError, KeyError, json.JSONDecodeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    print("Confidential design-only task list written; no reviews or release produced.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
