"""Synthetic CPU checks: results are not empirical research evidence."""
import copy
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fid_evaluation import (FeatureMetadata, FeatureStats, evaluate_matched, extract_features,
                            feature_statistics, fid_from_statistics, preflight,
                            select_reference, sha256_bytes, validate_matched_methods,
                            validate_reference, verify_image_bytes)

H = sha256_bytes(b"fixture")
META = FeatureMetadata("synthetic", "v1", H, H, 2, "toy CPU arrays")


@pytest.fixture
def data():
    inventory = [{"image_id": str(i), "image_sha256": sha256_bytes(str(i).encode()),
                  "captions": [{"caption_id": f"{i}-{j}", "text": f"caption {i} {j}"}
                               for j in range(2)]} for i in range(8)]
    provenance = {"name": "candidate COCO", "version": "example", "split": "val",
                  "license": "check independently", "distribution": "captions",
                  "annotations_sha256": H}
    return inventory, provenance


def test_deterministic_selection_and_reconstruction(data):
    inventory, provenance = data
    manifest = select_reference(inventory, count=4, seed=2, provenance=provenance)
    reversed_inventory = copy.deepcopy(inventory[::-1])
    for row in reversed_inventory:
        row["captions"].reverse()
    assert manifest == select_reference(reversed_inventory, count=4, seed=2, provenance=provenance)
    validate_reference(manifest, reversed_inventory, provenance=provenance)
    assert len({x["image_id"] for x in manifest["selection"]}) == 4
    assert "text" not in manifest["selection"][0]
    altered = copy.deepcopy(manifest)
    altered["selection"][0]["image_sha256"] = H
    with pytest.raises(ValueError, match="reconstruction"):
        validate_reference(altered, inventory, provenance=provenance)
    changed_source = copy.deepcopy(inventory)
    changed_source[0]["captions"][0]["text"] += " changed"
    with pytest.raises(ValueError, match="reconstruction"):
        validate_reference(manifest, changed_source, provenance=provenance)


def test_inventory_validation_and_bytes(data):
    inventory, provenance = data
    for count, seed in [(0, 1), (9, 1), (2, -1), (2, True)]:
        with pytest.raises(ValueError):
            select_reference(inventory, count=count, seed=seed, provenance=provenance)
    dup = copy.deepcopy(inventory)
    dup[0]["captions"][0]["caption_id"] = dup[1]["captions"][0]["caption_id"]
    with pytest.raises(ValueError, match="duplicate caption"):
        select_reference(dup, count=2, seed=1, provenance=provenance)
    verify_image_bytes(b"fixture", H)
    with pytest.raises(ValueError, match="mismatch"):
        verify_image_bytes(b"other", H)


def test_complete_matched_methods():
    expected = [{"sample_id": str(i), "caption_sha256": H, "seed": str(i)} for i in range(3)]
    rows = [dict(r, method=m, image_sha256=H) for r in expected for m in ("identity", "student")]
    output = validate_matched_methods(expected, rows, ["student", "identity"])
    assert output["count_per_method"] == 3
    assert output == validate_matched_methods(expected[::-1], rows[::-1], ["identity", "student"])
    with pytest.raises(ValueError, match="incomplete"):
        validate_matched_methods(expected, rows[:-2], ["identity", "student"])
    with pytest.raises(ValueError, match="duplicate"):
        validate_matched_methods(expected, rows + rows[:1], ["identity", "student"])
    bad = copy.deepcopy(rows)
    bad[0]["seed"] = "01"
    with pytest.raises(ValueError, match="seed"):
        validate_matched_methods(expected, bad, ["identity", "student"])
    bad = copy.deepcopy(rows)
    bad[0]["caption_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="unexpected"):
        validate_matched_methods(expected, bad, ["identity", "student"])


def test_synthetic_extractor_and_production_gate():
    inputs = np.array([[1, 2], [3, 4], [5, 6]])
    out = extract_features(inputs, lambda x: x * 2, metadata=META, mode="synthetic")
    np.testing.assert_array_equal(out, inputs * 2)
    with pytest.raises(RuntimeError, match="blocked"):
        extract_features(inputs, lambda x: x, metadata=META, mode="production_official")
    with pytest.raises(ValueError, match="shape"):
        extract_features(inputs, lambda x: x[:, :1], metadata=META, mode="synthetic")
    with pytest.raises(ValueError, match="finite"):
        extract_features(inputs, lambda x: x * float("nan"), metadata=META, mode="synthetic")
    with pytest.raises(ValueError, match="mode"):
        preflight(mode="official", metadata=META)


def test_statistics_and_closed_form_fid():
    with warnings.catch_warnings(record=True) as observed:
        warnings.simplefilter("always")
        a = feature_statistics([[0, 0], [2, 0], [1, 0]], metadata=META)
        b = feature_statistics([[1, 2], [3, 2], [2, 2]], metadata=META)
    np.testing.assert_allclose(a.mean, [1, 0])
    np.testing.assert_allclose(a.covariance, [[1, 0], [0, 0]])
    assert any("rank deficient" in str(w.message) for w in observed)
    assert any("finite-sample" in str(w.message) for w in observed)
    assert fid_from_statistics(a, a) == pytest.approx(0, abs=1e-12)
    assert fid_from_statistics(a, b) == pytest.approx(5)
    # Nonidentical diagonal covariances: sum of squared standard-deviation differences.
    x = FeatureStats(3, np.array([0., 0.]), np.diag([1., 4.]), META)
    y = FeatureStats(3, np.array([0., 0.]), np.diag([9., 16.]), META)
    assert fid_from_statistics(x, y) == pytest.approx(8)
    assert fid_from_statistics(y, x) == pytest.approx(8)
    rotated = FeatureStats(3, np.zeros(2), np.array([[2.5, -1.5], [-1.5, 2.5]]), META)
    assert fid_from_statistics(x, rotated) == pytest.approx(10 - 2 * np.sqrt(20.5))
    assert fid_from_statistics(rotated, x) == pytest.approx(10 - 2 * np.sqrt(20.5))


def test_end_to_end_synthetic_join_and_hash_verification(data):
    inventory, provenance = data
    manifest = select_reference(inventory, count=3, seed=9, provenance=provenance)
    selected = manifest["selection"]
    real = {row["image_id"]: row["image_id"].encode() for row in selected}
    expected = [{"sample_id": row["image_id"], "reference_image_id": row["image_id"],
                 "caption_sha256": row["text_sha256"], "seed": "0"} for row in selected]
    generated = {(row["sample_id"], method): row["sample_id"].encode() for row in expected for method in ("identity", "student")}
    rows = [dict(row, method=method, image_sha256=sha256_bytes(generated[(row["sample_id"], method)]))
            for row in expected for method in ("identity", "student")]
    def toy_extractor(blobs):
        return np.array([[float(int(b)), 0.] for b in blobs])
    params = dict(reference_manifest=manifest, inventory=inventory, provenance=provenance,
                  reference_bytes=real, expected=expected, generated_rows=rows,
                  generated_bytes=generated, methods=["identity", "student"],
                  extractor=toy_extractor, metadata=META, mode="synthetic")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = evaluate_matched(**params)
    assert result["not_official"] and result["real_count"] == 3
    assert result["generated_count_per_method"] == 3
    assert result["feature_metadata"]["weights_sha256"] == H
    assert len(result["reference_mapping_sha256"]) == 64
    assert result["scores"]["identity"] == pytest.approx(0, abs=1e-8)
    wrong_caption = copy.deepcopy(expected)
    wrong_caption[0]["caption_sha256"] = expected[1]["caption_sha256"]
    with pytest.raises(ValueError, match="caption does not match"):
        evaluate_matched(**dict(params, expected=wrong_caption))
    with pytest.raises(ValueError, match="cover all"):
        evaluate_matched(**dict(params, expected=expected[:-1]))
    changed = dict(generated)
    changed[next(iter(changed))] = b"invalid"
    with pytest.raises(ValueError, match="mismatch"):
        evaluate_matched(**dict(params, generated_bytes=changed))
    with pytest.raises(RuntimeError, match="blocked"):
        evaluate_matched(**dict(params, mode="production_official"))


def test_rank_small_samples_and_numeric_failures():
    with pytest.warns(RuntimeWarning, match="rank-deficient"):
        feature_statistics([[0, 0], [1, 1]], metadata=META)
    for bad in ([[1, 2]], [[1, 2], [float("inf"), 1]], [[True, False], [True, False]], [[1e308, 0], [-1e308, 0]]):
        with pytest.raises(ValueError):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                feature_statistics(bad, metadata=META)
    valid = FeatureStats(3, np.zeros(2), np.eye(2), META)
    for cov in (np.diag([-1., 1.]), np.array([[1., 2.], [0., 1.]]), np.full((2, 2), np.nan)):
        with pytest.raises(ValueError):
            fid_from_statistics(valid, FeatureStats(3, np.zeros(2), cov, META))
    mismatch = FeatureStats(3, np.zeros(2), np.eye(2), FeatureMetadata("other", "v1", H, H, 2, "toy CPU arrays"))
    with pytest.raises(ValueError, match="metadata mismatch"):
        fid_from_statistics(valid, mismatch)
    huge = FeatureStats(3, np.array([1e308, 0]), np.eye(2), META)
    with pytest.raises(ValueError, match="overflow"):
        fid_from_statistics(valid, huge)
