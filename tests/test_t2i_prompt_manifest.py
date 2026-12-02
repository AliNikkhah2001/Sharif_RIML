"""CPU-only tests using fabricated prompts, never benchmark outcomes."""
import copy
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import t2i_prompt_manifest as manifest


def row(text, category="color", source="train", index=1):
    return {"id": f"{category}_{source}:{index}", "category": category,
            "source_split": source, "source_file": f"{category}_{source}.txt",
            "source_line": index, "text": text,
            "normalized_sha256": manifest.sha(manifest.normalize(text).encode())}


def fixture_rows():
    result = []
    # Unique lexical anchors ensure these synthetic prompts are singleton groups.
    for category in manifest.CATEGORIES:
        for source, n in (("train", 35), ("val", 15)):
            for i in range(n):
                result.append(row(f"a red {category}{source}{i} and a blue object{category}{source}{i}",
                                  category, source, i + 1))
    return result


def test_grouping_links_swaps_categories_sources_and_transitive_bridges():
    rows = [row("a green bench and a red car", index=1),
            row("a red bench and a green car", "shape", "val", 2),
            row("a wooden bench and a glass car", "texture", "train", 3),
            row("a car and a bench", "texture", "val", 4),
            row("a red boat and a blue shoe", index=5)]
    groups = manifest.group_prompts(rows)
    assert sorted(map(len, groups)) == [1, 4]
    assert len({r["category"] for r in max(groups, key=len)}) == 3
    assert len({r["source_split"] for r in max(groups, key=len)}) == 2


def test_unselected_bridge_still_connects_selected_candidates():
    rows = [row("a red cat and a blue dog", index=1),
            row("a cat and a dog and a cow", "shape", "val", 2),
            row("a dog and a cow", "texture", "train", 3)]
    assert len(manifest.group_prompts(rows)) == 1


def test_exact_counts_reproducibility_source_and_unique_seeds():
    rows = fixture_rows()
    a = manifest.build_manifest(rows, {"synthetic": True}, 42)
    b = manifest.build_manifest(list(reversed(rows)), {"synthetic": True}, 42)
    assert a == b
    assert a["status"].startswith("DRAFT")
    assert a["counts"] == {s: dict.fromkeys(manifest.CATEGORIES, 30 if s == "train" else 5)
                           for s in manifest.SPLITS}
    assert len(a["prompts"]) == 120
    assert len({r["normalized_sha256"] for r in a["prompts"]}) == 120
    assert len({seed for r in a["prompts"] for seed in r["noise_seeds"]}) == 1440
    manifest.validate_manifest(a["prompts"])
    assert manifest.build_manifest(rows, {"synthetic": True}, 43) != a


def test_too_large_and_mixed_source_groups_fail_instead_of_truncating():
    rows = [row(f"a red shared and a blue anchor with unique{i}", "color", "train", i)
            for i in range(40)]
    with pytest.raises(ValueError, match="Could not safely meet"):
        manifest.build_manifest(rows, {}, 1, attempts=2)
    groups = manifest.group_prompts([row("a red cat and a blue dog", source="train"),
                                     row("a blue cat and a red dog", source="val")])
    with pytest.raises(ValueError, match="Could not safely meet"):
        manifest.choose_groups(groups, "train", dict.fromkeys(manifest.CATEGORIES, 1), 1, 2)


def test_validation_rejects_leakage_source_errors_duplicates_and_collisions():
    records = manifest.build_manifest(fixture_rows(), {}, 3)["prompts"]
    train = next(i for i, r in enumerate(records) if r["split"] == "train")
    held = next(i for i, r in enumerate(records) if r["split"] == "test")
    for mutate, message in [
        (lambda a: a[held].update(group_id=a[train]["group_id"]), "group leakage"),
        (lambda a: a[held].update(source_split="train"), "Source/split mismatch"),
        (lambda a: a[held].update(text=a[train]["text"], normalized_sha256=a[train]["normalized_sha256"]), "Cross-split lexical grouping leakage"),
        (lambda a: a[held]["noise_seeds"].__setitem__(0, a[train]["noise_seeds"][0]), "Seed collision"),
        (lambda a: a[held].update(text="tampered"), "text/hash mismatch"),
    ]:
        altered = copy.deepcopy(records)
        mutate(altered)
        with pytest.raises(ValueError, match=message):
            manifest.validate_manifest(altered)


def test_source_hash_and_missing_license_fail_closed(tmp_path, monkeypatch):
    (tmp_path / "License.txt").write_text("MIT License\nCopyright (c) 2023 HKU\n")
    monkeypatch.setattr(manifest, "LICENSE_SHA256", manifest.sha((tmp_path / "License.txt").read_bytes()))
    directory = tmp_path / "examples" / "dataset"
    directory.mkdir(parents=True)
    for name in manifest.SOURCE_HASHES:
        (directory / f"{name}.txt").write_text("a synthetic prompt\n")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        manifest.load_sources(tmp_path)
    monkeypatch.setattr(manifest, "SOURCE_HASHES", {name: manifest.sha(b"a synthetic prompt\n")
                                                    for name in manifest.SOURCE_HASHES})
    rows, source = manifest.load_sources(tmp_path)
    assert len(rows) == 6 and len(source["files"]) == 6
    assert "Copyright (c) 2023 HKU" in source["license_text"]
    (tmp_path / "License.txt").unlink()
    with pytest.raises(ValueError, match="license"):
        manifest.load_sources(tmp_path)


def test_cli_failure_does_not_create_output(tmp_path):
    output = tmp_path / "manifest.json"
    assert manifest.main(["--source", str(tmp_path), "--output", str(output), "--seed", "9"]) == 1
    assert not output.exists()


def test_invalid_seed_rejected():
    for seed in (-1, True, "3", 1 << 64):
        with pytest.raises(ValueError, match="Seed"):
            manifest.build_manifest(fixture_rows(), {}, seed)


def test_irregular_nouns_and_weak_candidate_signals():
    assert manifest.tokens("dice and die and children and mice") == {"die", "child", "mouse"}
    dice = [row("a cubic dice and a cylindrical flashlight", "shape", "train", 29),
            row("a cubic die and a cylindrical flashlight", "shape", "val", 200)]
    assert len(manifest.group_prompts(dice)) == 1
    # One shared object does not itself imply equivalence, but remains visible.
    pair = [dict(row("a red cat and a blue dog", index=1), split="train"),
            dict(row("a green cat and a yellow boat", source="val", index=2), split="test")]
    assert len(manifest.group_prompts(pair)) == 2
    report = manifest.cross_split_candidates(pair)
    assert report[0]["shared_content_tokens"] == ["cat"]
    assert report[0]["same_coarse_template"] is True
    template_only = [pair[0], dict(row("a green fish and a yellow boat", source="val", index=3), split="test")]
    assert manifest.cross_split_candidates(template_only)[0]["shared_content_tokens"] == []


@pytest.fixture
def source_fixture(tmp_path, monkeypatch):
    (tmp_path / "License.txt").write_text("Synthetic test license\n")
    monkeypatch.setattr(manifest, "LICENSE_SHA256", manifest.sha((tmp_path / "License.txt").read_bytes()))
    directory = tmp_path / "examples" / "dataset"
    directory.mkdir(parents=True)
    hashes = {}
    for category in manifest.CATEGORIES:
        for source, n in (("train", 35), ("val", 15)):
            name = f"{category}_{source}"
            text = "".join(f"a red {name}anchor{i} and a blue {name}object{i}\n" for i in range(n))
            (directory / f"{name}.txt").write_text(text)
            hashes[name] = manifest.sha(text.encode())
    monkeypatch.setattr(manifest, "SOURCE_HASHES", hashes)
    rows, provenance = manifest.load_sources(tmp_path)
    return tmp_path, manifest.build_manifest(rows, provenance, 42)


def test_full_source_reconstruction_and_tampering(source_fixture):
    root, result = source_fixture
    manifest.validate_full_source_manifest(result, root)
    assert all(isinstance(s, str) and 0 <= int(s) <= manifest.MAX_U64
               for r in result["prompts"] for s in r["noise_seeds"])
    def mutate_text(r):
        r["text"] = "a fabricated prompt"
        r["normalized_sha256"] = manifest.sha(manifest.normalize(r["text"]).encode())
    modifications = [
        lambda a: a["source"]["files"]["shape_val"].update(sha256="0" * 64),
        lambda a: a["source"].update(license_text="forged"),
        lambda a: mutate_text(a["prompts"][0]),
        lambda a: a["prompts"][0].update(source_line=999),
        lambda a: a["prompts"][0].update(group_id="0" * 64),
        lambda a: a["prompts"][0]["noise_seeds"].__setitem__(0, "123"),
        lambda a: a["prompts"][0]["noise_seeds"].__setitem__(0, 123),
        lambda a: a["prompts"][0]["noise_seeds"].__setitem__(0, str(1 << 64)),
        lambda a: a["prompts"][0]["noise_seeds"].__setitem__(0, "01"),
        lambda a: a["prompts"][0]["noise_seeds"].__setitem__(0, a["prompts"][1]["noise_seeds"][0]),
        lambda a: a.update(selection_seed=42),
        lambda a: a.update(selection_attempt_limit=True),
        lambda a: a["cross_split_candidates"].clear(),
        lambda a: a.update(unexpected=True),
    ]
    for change in modifications:
        altered = copy.deepcopy(result)
        change(altered)
        with pytest.raises(ValueError):
            manifest.validate_full_source_manifest(altered, root)


@pytest.mark.parametrize("source", sorted(manifest.SOURCE_HASHES))
def test_all_source_hashes_independently_checked(source_fixture, source):
    root, result = source_fixture
    path = root / "examples" / "dataset" / f"{source}.txt"
    path.write_bytes(path.read_bytes() + b"tampered\n")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        manifest.validate_full_source_manifest(result, root)


def test_license_tampering_rejected(source_fixture):
    root, result = source_fixture
    (root / "License.txt").write_text("tampered")
    with pytest.raises(ValueError, match="license SHA-256"):
        manifest.validate_full_source_manifest(result, root)


def test_validation_rejects_unselected_full_source_bridge(source_fixture, monkeypatch):
    root, result = source_fixture
    rows, _ = manifest.load_sources(root)
    train = next(r for r in result["prompts"] if r["split"] == "train")
    held = next(r for r in result["prompts"] if r["split"] == "test")
    selected = {r["id"] for r in result["prompts"]}
    bridge = next(r for r in rows if r["id"] not in selected)
    path = root / bridge["source_file"]
    lines = path.read_text().splitlines()
    lines[bridge["source_line"] - 1] = train["text"] + " and " + held["text"]
    path.write_text("\n".join(lines) + "\n")
    hashes = dict(manifest.SOURCE_HASHES)
    hashes[f'{bridge["category"]}_{bridge["source_split"]}'] = manifest.sha(path.read_bytes())
    monkeypatch.setattr(manifest, "SOURCE_HASHES", hashes)
    _, provenance = manifest.load_sources(root)
    result["source"] = provenance
    manifest.validate_manifest(result["prompts"])
    with pytest.raises(ValueError, match="Full-source group ID mismatch"):
        manifest.validate_full_source_manifest(result, root)


def test_cli_runs_full_validation_before_creating_file(source_fixture, monkeypatch, tmp_path):
    root, _ = source_fixture
    target = tmp_path / "new.json"
    def reject(*args):
        raise ValueError("independent validation failed")
    monkeypatch.setattr(manifest, "validate_full_source_manifest", reject)
    assert manifest.main(["--source", str(root), "--output", str(target), "--seed", "42"]) == 1
    assert not target.exists()
