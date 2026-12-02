"""Synthetic CPU-only mechanics; none of these constitute human judgments."""
import copy
import hashlib
import itertools
import json
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import t2i_bounded_review as bounded
import t2i_prompt_manifest as upstream


def registration(mh="a" * 64, retrieval="42", sampling="73"):
    return {"schema": bounded.REGISTRATION_SCHEMA, "manifest_sha256": mh,
            "retrieval_seed": retrieval, "sampling_seed": sampling}


def fixture(n_selected=12, n_unselected=45):
    rows = [{"id": f"id{i:03}", "text": f"a red object{i} and a blue thing{i}"}
            for i in range(n_selected + n_unselected)]
    candidate = {"prompts": [dict(r, split=upstream.SPLITS[i % 3]) for i, r in enumerate(rows[:n_selected])]}
    return candidate, rows


def pairs(values):
    return {tuple(x) for x in values}


def test_queue_matches_bruteforce_spec_and_is_permutation_invariant():
    candidate, rows = fixture()
    # Supply exact, bag, shared-token and template ties in both hops.
    rows[12]["text"] = rows[0]["text"]
    rows[13]["text"] = "blue thing0 and a red object0 a"
    rows[14]["text"] = "a green object0 and a yellow boat"
    reg = registration()
    result = bounded._build(candidate, rows, "a" * 64, reg)
    altered = {"prompts": list(reversed(candidate["prompts"]))}
    assert result == bounded._build(altered, list(reversed(rows)), "a" * 64, reg)
    features = {r["id"]: bounded._features(r["text"]) for r in rows}
    selected = {r["id"]: r for r in candidate["prompts"]}
    unselected = sorted(set(features) - set(selected))
    def rank(anchor, other):
        return (*(-x for x in bounded._prefix(features[anchor], features[other])),
                bounded._tie(reg["retrieval_seed"], anchor, other), other)
    first = set()
    endpoints = set()
    for anchor in selected:
        for other in sorted(unselected, key=lambda x: rank(anchor, x))[:20]:
            first.add(tuple(sorted((anchor, other))))
            endpoints.add(other)
    second = set()
    for anchor in endpoints:
        other = min((x for x in unselected if x != anchor), key=lambda x: rank(anchor, x))
        second.add(tuple(sorted((anchor, other))))
    assert pairs(result["retrieval"]["first_hop"]) == first
    assert pairs(result["retrieval"]["second_hop"]) == second
    assert pairs(result["retrieved_pairs"]) == first | second
    expected_selected = {tuple(sorted((a, b))) for a, b in itertools.combinations(selected, 2)
                         if selected[a]["split"] != selected[b]["split"]}
    assert pairs(result["selected_cross_split_pairs"]) == expected_selected
    assert len(expected_selected) == 48
    assert result["queue_commitment_sha256"] == bounded.object_hash({"selected_cross_split_pairs": result["selected_cross_split_pairs"], "retrieved_pairs": result["retrieved_pairs"]})
    assert result["design_sha256"] == bounded.object_hash({k: v for k, v in result.items() if k != "design_sha256"})


def test_zero_signal_cutoffs_and_tiebreak_encoding():
    candidate = {"prompts": [{"id": "s", "text": "apple", "split": "train"}]}
    rows = [{"id": "s", "text": "apple"}] + [{"id": f"u{i:02}", "text": f"pear{i} pear{i}"} for i in range(25)]
    result = bounded._build(candidate, rows, "a" * 64, registration())
    stats = result["retrieval_counts"]["first_hop"]
    assert stats["zero_signal_selections_before_dedup"] == 20
    assert stats["anchors_cutoff_tie_excluded"] == 1
    assert stats["cutoff_tie_excluded_total"] == 5
    expected = hashlib.sha256(bounded.canonical(["42", "s", "u00"])).hexdigest()
    assert bounded._tie("42", "u00", "s") == expected


def test_sampling_universe_conditional_populations_and_disjointness():
    candidate, rows = fixture(20, 60)
    result = bounded._build(candidate, rows, "a" * 64, registration())
    selected = {r["id"] for r in candidate["prompts"]}
    unselected = {r["id"] for r in rows} - selected
    adjacent = {tuple(sorted(p)) for p in itertools.product(selected, unselected)}
    unselected_pairs = set(itertools.combinations(sorted(unselected), 2))
    queue = pairs(result["retrieved_pairs"])
    first = pairs(result["samples"]["selected_adjacent"]["pairs"])
    second = pairs(result["samples"]["remaining"]["pairs"])
    assert first <= adjacent - queue
    assert second <= (adjacent | unselected_pairs) - queue - first
    assert not first & second and not queue & (first | second)
    i1, i2 = result["samples"]["selected_adjacent"], result["samples"]["remaining"]
    assert i1["population_size"] == len(adjacent - queue)
    assert i2["population_size"] == len((adjacent | unselected_pairs) - queue - first)
    assert len(first) == i1["actual"] == 300
    assert len(second) == i2["actual"] == 600
    assert i1["sampling_fraction_not_exact_inclusion_probability"] == {"numerator": 300, "denominator": i1["population_size"]}
    assert i2["sampling_fraction_not_exact_inclusion_probability"] == {"numerator": 600, "denominator": i2["population_size"]}
    assert result == bounded._build(candidate, rows, "a" * 64, registration())
    changed = bounded._build(candidate, rows, "a" * 64, registration(sampling="74"))
    assert result["retrieved_pairs"] == changed["retrieved_pairs"]
    assert first != pairs(changed["samples"]["selected_adjacent"]["pairs"])


@pytest.mark.parametrize("ns,nu", [(0, 0), (1, 0), (1, 1), (1, 3), (5, 10)])
def test_tiny_populations_census_and_empty(ns, nu):
    candidate, rows = fixture(ns, nu)
    result = bounded._build(candidate, rows, "a" * 64, registration())
    for sample in result["samples"].values():
        assert sample["actual"] == sample["population_size"]
        assert sample["sampling_fraction_not_exact_inclusion_probability"] == ({"numerator": sample["actual"], "denominator": sample["actual"]} if sample["actual"] else None)
    assert len(result["retrieval"]["first_hop"]) == ns * min(nu, 20)
    if nu == 1:
        assert not result["retrieval"]["second_hop"]


def test_universe_index_roundtrip_and_uniform_rank_mapping():
    for ns in range(5):
        for nu in range(7):
            u = bounded._Universe([f"s{i}" for i in range(ns)], [f"u{i}" for i in range(nu)])
            observed = [u.pair(i) for i in range(u.total)]
            assert len(set(observed)) == u.total
            assert all(u.index(p) == i for i, p in enumerate(observed))
            assert u.adjacent == ns * nu
            for excluded in ([], list(range(0, u.total, 2)), list(range(u.total))):
                expected = [i for i in range(u.total) if i not in excluded]
                assert [bounded._available_index(i, excluded, u.total) for i in range(len(expected))] == expected


def test_floyd_sample_indices_edge_cases_and_determinism():
    for n in range(20):
        for k in range(n + 1):
            sample = bounded._sample_indices(n, k, "1", "x")
            assert len(sample) == len(set(sample)) == k
            assert all(0 <= i < n for i in sample)
            assert sample == bounded._sample_indices(n, k, "1", "x")
    assert bounded._sample_indices(100, 10, "1", "x") != bounded._sample_indices(100, 10, "2", "x")


def test_invalid_inputs_and_registration():
    candidate, rows = fixture()
    for reg in [registration(retrieval="-1"), registration(sampling="01"), registration(sampling=str(1 << 64)),
                registration(retrieval=True), registration(mh="b" * 64), dict(registration(), extra=1)]:
        with pytest.raises(ValueError):
            bounded._build(candidate, rows, "a" * 64, reg)
    for c, r in [(candidate, rows + [rows[0]]),
                 ({"prompts": candidate["prompts"] + [candidate["prompts"][0]]}, rows),
                 (candidate, rows[1:]),
                 ({"prompts": [dict(candidate["prompts"][0], text="tampered")]}, rows),
                 ({"prompts": [dict(candidate["prompts"][0], split="other")]}, rows),
                 (candidate, [dict(rows[0], text=" ")] + rows[1:])]:
        with pytest.raises(ValueError):
            bounded._build(c, r, "a" * 64, registration())
    with pytest.raises(ValueError, match="Duplicate"):
        bounded._strict_json('{"x":1,"x":2}')


@pytest.fixture
def pinned_synthetic(tmp_path, monkeypatch):
    root = tmp_path / "source"
    directory = root / "examples" / "dataset"
    directory.mkdir(parents=True)
    (root / "License.txt").write_text("Synthetic test license\n")
    monkeypatch.setattr(upstream, "LICENSE_SHA256", upstream.sha((root / "License.txt").read_bytes()))
    hashes = {}
    for category in upstream.CATEGORIES:
        for source, n in (("train", 35), ("val", 15)):
            name = f"{category}_{source}"
            content = "".join(f"a red {name}anchor{i} and a blue {name}object{i}\n" for i in range(n))
            (directory / f"{name}.txt").write_text(content)
            hashes[name] = upstream.sha(content.encode())
    monkeypatch.setattr(upstream, "SOURCE_HASHES", hashes)
    rows, provenance = upstream.load_sources(root)
    manifest = upstream.build_manifest(rows, provenance, 42)
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest))
    mh = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    reg_path = tmp_path / "registration.json"
    reg_path.write_text(json.dumps(registration(mh)))
    rh = hashlib.sha256(reg_path.read_bytes()).hexdigest()
    return root, manifest_path, reg_path, rh


def test_full_pinned_validation_and_no_text_in_confidential_output(pinned_synthetic, tmp_path):
    root, manifest_path, reg_path, rh = pinned_synthetic
    result = bounded.generate(manifest_path, root, reg_path, rh)
    assert len(result["selected_cross_split_pairs"]) == 2925
    assert result["pair_universe"]["selected"] == 120
    assert result["pair_universe"]["unselected"] == 30
    assert "a red color_trainanchor" not in json.dumps(result)
    assert '"text"' not in json.dumps(result)
    outdir = tmp_path / "private"
    outdir.mkdir(mode=0o700)
    target = outdir / "design.json"
    bounded._write_confidential(target, result)
    assert os.stat(target).st_mode & 0o777 == 0o600
    assert json.loads(target.read_bytes()) == json.loads(bounded.canonical(result))
    with pytest.raises(FileExistsError):
        bounded._write_confidential(target, result)
    outdir.chmod(0o755)
    with pytest.raises(ValueError, match="inaccessible"):
        bounded._write_confidential(outdir / "another", result)


def test_source_manifest_and_registration_tampering_fails(pinned_synthetic, tmp_path):
    root, manifest_path, reg_path, rh = pinned_synthetic
    with pytest.raises(ValueError, match="Registration hash"):
        bounded.generate(manifest_path, root, reg_path, "0" * 64)
    manifest_path.write_bytes(manifest_path.read_bytes() + b" ")
    with pytest.raises(ValueError, match="candidate hash"):
        bounded.generate(manifest_path, root, reg_path, rh)
    manifest_path.write_bytes(manifest_path.read_bytes()[:-1])
    source = root / "examples" / "dataset" / "shape_val.txt"
    source.write_bytes(source.read_bytes() + b"modified\n")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        bounded.generate(manifest_path, root, reg_path, rh)
    out = tmp_path / "output"
    args = ["--manifest", str(manifest_path), "--source", str(root), "--registration", str(reg_path), "--registration-sha256", rh, "--output", str(out)]
    assert bounded.main(args) == 1
    assert not out.exists()
