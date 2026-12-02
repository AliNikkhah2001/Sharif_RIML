"""CPU FID building blocks and synthetic-only injected extractor.

For actual image directories use the separate pinned pytorch-fid runner in
fid_runner.py; its input provenance still requires independent verification.
The COCO reference is a candidate, not an approved default. Hashes are
integrity checks, not proof of provenance. Float64 covariance uses n-1.
"""
from __future__ import annotations

import hashlib
import json
import re
import warnings
from collections.abc import Mapping
from dataclasses import asdict, dataclass

import numpy as np

SCHEMA = "fid-reference-selection-v1"
_SHA = re.compile(r"[0-9a-f]{64}\Z")


def _text(value, name):
    if not isinstance(value, str) or not value or value != value.strip():
        raise ValueError(f"{name} must be a nonempty trimmed string")
    return value


def _digest(value, name):
    if not isinstance(value, str) or not _SHA.fullmatch(value):
        raise ValueError(f"{name} must be a lowercase SHA-256 hex digest")
    return value


def sha256_bytes(data):
    if not isinstance(data, bytes):
        raise ValueError("expected bytes")
    return hashlib.sha256(data).hexdigest()


def _canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")


def _hash_object(value):
    return sha256_bytes(_canonical(value))


def _rank(seed, stream, key):
    return _hash_object([SCHEMA, str(seed), stream, key])


def select_reference(inventory, *, count, seed, provenance):
    """Select unique images and one caption per image from caller-supplied inventory.

    Rows: image_id (string), image_sha256 (hash of actual local image bytes),
    captions (list of {caption_id, text}). IDs are unique across the inventory;
    input ordering is irrelevant. Selection hashes original caption text, not
    normalized text; no path handling, download, or dataset content is provided.
    Provenance requires name, version, split, license, distribution and
    annotations_sha256, all independently established by the caller.
    """
    if type(seed) is not int or seed < 0 or type(count) is not int or count < 1:
        raise ValueError("seed must be a nonnegative integer and count a positive integer")
    fields = ("name", "version", "split", "license", "distribution", "annotations_sha256")
    if not isinstance(provenance, Mapping) or set(provenance) != set(fields):
        raise ValueError("provenance must contain exactly the required fields")
    provenance = {k: _text(provenance[k], k) for k in fields}
    _digest(provenance["annotations_sha256"], "annotations_sha256")
    if not isinstance(inventory, (list, tuple)) or count > len(inventory):
        raise ValueError("count exceeds inventory or inventory is invalid")
    images, caption_ids = {}, set()
    for row in inventory:
        if not isinstance(row, Mapping) or set(row) != {"image_id", "image_sha256", "captions"}:
            raise ValueError("invalid image inventory row")
        image_id = _text(row["image_id"], "image_id")
        if image_id in images:
            raise ValueError("duplicate image ID")
        image_hash = _digest(row["image_sha256"], "image_sha256")
        if not isinstance(row["captions"], (list, tuple)) or not row["captions"]:
            raise ValueError("each image requires captions")
        captions = []
        for caption in row["captions"]:
            if not isinstance(caption, Mapping) or set(caption) != {"caption_id", "text"}:
                raise ValueError("invalid caption")
            cid = _text(caption["caption_id"], "caption_id")
            text = _text(caption["text"], "caption text")
            if cid in caption_ids:
                raise ValueError("duplicate caption ID")
            caption_ids.add(cid)
            captions.append({"caption_id": cid, "text_sha256": sha256_bytes(text.encode("utf-8"))})
        images[image_id] = {"image_id": image_id, "image_sha256": image_hash,
                            "captions": sorted(captions, key=lambda c: c["caption_id"])}
    source = [images[k] for k in sorted(images)]
    selected = sorted(images, key=lambda k: (_rank(seed, "image", k), k))[:count]
    records = []
    for image_id in sorted(selected):
        row = images[image_id]
        caption = min(row["captions"], key=lambda c: (_rank(seed, "caption", [image_id, c["caption_id"]]), c["caption_id"]))
        records.append({"image_id": image_id, "image_sha256": row["image_sha256"], **caption})
    manifest = {"schema": SCHEMA, "seed": str(seed), "count": count,
                "provenance": provenance, "source_inventory_sha256": _hash_object(source),
                "selection": records, "selection_policy": "sha256 rank images then one caption per image; ID tie-break"}
    manifest["manifest_sha256"] = _hash_object(manifest)
    return manifest


def validate_reference(manifest, inventory, *, provenance):
    """Reconstruct entire selection against an independently supplied inventory."""
    try:
        seed = manifest["seed"]
        if not isinstance(seed, str) or re.fullmatch(r"0|[1-9][0-9]*", seed) is None:
            raise ValueError("invalid seed")
        expected = select_reference(inventory, count=manifest["count"], seed=int(seed), provenance=provenance)
        if _canonical(expected) != _canonical(manifest):
            raise ValueError("reference manifest differs from reconstruction")
    except (KeyError, TypeError, OverflowError) as exc:
        raise ValueError("malformed reference manifest") from exc


def verify_image_bytes(data, expected_sha256):
    """Verify bytes actually read locally before decoding or extraction."""
    if sha256_bytes(data) != _digest(expected_sha256, "image_sha256"):
        raise ValueError("image bytes SHA-256 mismatch")


def validate_matched_methods(expected, rows, methods):
    """Exact join to independent expected generation keys, including all-missing keys.

    Expected entries are {sample_id, caption_sha256, seed}; rows additionally
    have method and image_sha256. Seed is a canonical nonnegative decimal string.
    This checks identifiers and digests, not whether images were actually produced
    with the stated prompt/seed; verify generation records independently.
    """
    methods = tuple(methods)
    if not methods or len(set(methods)) != len(methods):
        raise ValueError("methods must be nonempty and unique")
    for method in methods:
        _text(method, "method")
    def key(row):
        sample = _text(row["sample_id"], "sample_id")
        caption = _digest(row["caption_sha256"], "caption_sha256")
        seed = row["seed"]
        if not isinstance(seed, str) or re.fullmatch(r"0|[1-9][0-9]*", seed) is None:
            raise ValueError("invalid seed")
        return sample, caption, seed
    try:
        expected = list(expected)
        keys = [key(r) for r in expected]
        if not keys or len(set(keys)) != len(keys) or len({k[0] for k in keys}) != len(keys):
            raise ValueError("expected sample IDs must be nonempty and unique")
        allowed = set(keys)
        seen = {}
        for row in rows:
            k = key(row)
            method = _text(row["method"], "method")
            _digest(row["image_sha256"], "image_sha256")
            if k not in allowed or method not in methods:
                raise ValueError("unexpected generated key or method")
            pair = (k, method)
            if pair in seen:
                raise ValueError("duplicate generated key")
            seen[pair] = {"sample_id": k[0], "caption_sha256": k[1], "seed": k[2],
                          "method": method, "image_sha256": row["image_sha256"]}
        if len(seen) != len(keys) * len(methods):
            raise ValueError("incomplete matched-method generation")
        result = [seen[k] for k in sorted(seen)]
        return {"count_per_method": len(keys), "methods": sorted(methods),
                "rows": result, "rows_sha256": _hash_object(result),
                "expected_sha256": _hash_object(sorted(keys))}
    except (KeyError, TypeError) as exc:
        raise ValueError("malformed matching records") from exc


@dataclass(frozen=True)
class FeatureMetadata:
    """Identity of extractor and exact preprocessing; hashes are caller-supplied."""
    backend: str
    version: str
    weights_sha256: str
    preprocess_sha256: str
    feature_dimension: int
    input_spec: str

    def __post_init__(self):
        for name in ("backend", "version", "input_spec"):
            _text(getattr(self, name), name)
        _digest(self.weights_sha256, "weights_sha256")
        _digest(self.preprocess_sha256, "preprocess_sha256")
        if type(self.feature_dimension) is not int or self.feature_dimension < 1:
            raise ValueError("feature_dimension must be positive")


def preflight(*, mode, metadata):
    """Reject production until a verified backend, weights and input path exist.

    A caller-provided metadata string or hash does not verify an extractor. This
    module deliberately has no allowlist or self-attestation bypass. Synthetic
    mode permits injected callables but its output is not official FID.
    """
    if not isinstance(metadata, FeatureMetadata):
        raise ValueError("FeatureMetadata required")
    if mode == "production_official":
        raise RuntimeError("official FID blocked: verified Inception backend, weights and inputs not implemented")
    if mode != "synthetic":
        raise ValueError("mode must be synthetic or production_official")


def extract_features(inputs, extractor, *, metadata, mode):
    """Call injected extractor once on a sized batch; validate output shape/values.

    The extractor owns preprocessing. Its identity and input claims are not
    verified by this synthetic-only adapter. No batching or image loading here.
    """
    preflight(mode=mode, metadata=metadata)
    if not callable(extractor):
        raise ValueError("extractor must be callable")
    try:
        count = len(inputs)
    except TypeError as exc:
        raise ValueError("inputs must be sized") from exc
    if count < 2:
        raise ValueError("at least two inputs required")
    features = _features(extractor(inputs))
    if features.shape != (count, metadata.feature_dimension):
        raise ValueError("extractor feature shape mismatch")
    return features


def _features(features):
    try:
        a = np.asarray(features)
        if a.ndim != 2 or a.shape[0] < 2 or a.shape[1] < 1 or a.dtype.kind not in "iuf":
            raise ValueError("features must be a real numeric (n>=2, d>=1) matrix")
        a = a.astype(np.float64)
    except (TypeError, OverflowError) as exc:
        raise ValueError("invalid features") from exc
    if not np.isfinite(a).all():
        raise ValueError("features must be finite")
    return a


@dataclass(frozen=True)
class FeatureStats:
    n: int
    mean: np.ndarray
    covariance: np.ndarray
    metadata: FeatureMetadata


def feature_statistics(features, *, metadata):
    if not isinstance(metadata, FeatureMetadata):
        raise ValueError("FeatureMetadata required")
    a = _features(features)
    n, d = a.shape
    if d != metadata.feature_dimension:
        raise ValueError("feature dimension mismatch")
    if n <= d:
        warnings.warn(f"rank-deficient sample covariance: n={n} <= dimension={d}", RuntimeWarning, stacklevel=2)
    warnings.warn("FID has finite-sample bias; small samples are exploratory and equal counts do not remove model-dependent bias", RuntimeWarning, stacklevel=2)
    with np.errstate(over="ignore", invalid="ignore"):
        mean = np.mean(a, axis=0)
        centered = a - mean
        covariance = (centered.T @ centered) / (n - 1)
    if not np.isfinite(mean).all() or not np.isfinite(covariance).all():
        raise ValueError("feature statistics overflow")
    if n > d and np.linalg.matrix_rank(covariance) < d:
        warnings.warn("empirical covariance is rank deficient", RuntimeWarning, stacklevel=2)
    return FeatureStats(n, mean, covariance, metadata)


def _psd(matrix, name):
    if not np.isfinite(matrix).all():
        raise ValueError(f"{name} must be finite")
    scale = max(float(np.max(np.abs(matrix))), np.finfo(float).tiny)
    if np.max(np.abs(matrix - matrix.T)) > 1e-10 * scale:
        raise ValueError(f"{name} must be symmetric")
    symmetric = (matrix / 2) + (matrix.T / 2)
    values, vectors = np.linalg.eigh(symmetric)
    if not np.isfinite(values).all():
        raise ValueError(f"{name} eigendecomposition overflow")
    tolerance = 1e-10 * scale * matrix.shape[0]
    if values.min() < -tolerance:
        raise ValueError(f"{name} must be positive semidefinite")
    return np.maximum(values, 0), vectors


def fid_from_statistics(real, generated):
    """Squared Gaussian Wasserstein distance; no diagonal jitter is added.

    Covariance square root is the symmetric PSD sandwich, not sqrt(C1*C2).
    Tiny relative negative eigenvalues and final cancellation are clipped; large
    violations and any nonfinite intermediate are errors. Metadata must match.
    Equal real/generated counts are NOT required; method counts must be matched
    separately with validate_matched_methods. This is a plug-in estimator.
    """
    if not isinstance(real, FeatureStats) or not isinstance(generated, FeatureStats):
        raise ValueError("FeatureStats required")
    if real.metadata != generated.metadata or not isinstance(real.metadata, FeatureMetadata):
        raise ValueError("feature metadata mismatch")
    d = real.metadata.feature_dimension
    for s in (real, generated):
        if type(s.n) is not int or s.n < 2:
            raise ValueError("invalid sample count")
        if not isinstance(s.mean, np.ndarray) or not isinstance(s.covariance, np.ndarray) or s.mean.shape != (d,) or s.covariance.shape != (d, d):
            raise ValueError("invalid statistics dimensions")
        if s.mean.dtype.kind not in "iuf" or s.covariance.dtype.kind not in "iuf" or not np.isfinite(s.mean).all():
            raise ValueError("invalid statistics values")
    ar, ur = _psd(real.covariance.astype(np.float64), "real covariance")
    _psd(generated.covariance.astype(np.float64), "generated covariance")
    with np.errstate(over="ignore", invalid="ignore"):
        root = (ur * np.sqrt(ar)) @ ur.T
        middle = root @ generated.covariance @ root
    if not np.isfinite(middle).all():
        raise ValueError("FID covariance product overflow")
    eig, _ = _psd(middle, "covariance sandwich")
    with np.errstate(over="ignore", invalid="ignore"):
        difference = real.mean - generated.mean
        mean_term = float(difference @ difference)
        trace_term = float(np.trace(real.covariance) + np.trace(generated.covariance))
        cross = float(2 * np.sqrt(eig).sum())
        result = mean_term + trace_term - cross
    if not all(np.isfinite(x) for x in (mean_term, trace_term, cross, result)):
        raise ValueError("FID calculation overflow")
    tolerance = 1e-9 * max(mean_term, abs(trace_term), abs(cross), np.finfo(float).tiny)
    if result < -tolerance:
        raise ValueError("FID substantially negative from numerical instability")
    return max(0.0, result)


def evaluate_matched(*, reference_manifest, inventory, provenance, reference_bytes,
                     expected, generated_rows, generated_bytes, methods,
                     extractor, metadata, mode):
    """Integrate a separate reference, exact method join, extraction and FID.

    reference_bytes maps image_id to encoded image bytes; generated_bytes maps
    (sample_id, method) to bytes. Each expected generation record must also
    identify its selected reference_image_id and its exact selected caption hash.
    Every selected reference image must occur at least once; repeated seeds per
    caption are allowed. Each input is passed as bytes to the same injected
    extractor. This synthetic path checks bytes and declared keys,
    not image decoding, generation provenance or backend identity. No scores
    returned by it should be presented as official or research evidence.
    """
    preflight(mode=mode, metadata=metadata)
    validate_reference(reference_manifest, inventory, provenance=provenance)
    methods = tuple(methods)
    expected = list(expected)
    selection = reference_manifest["selection"]
    selected_captions = {row["image_id"]: row["text_sha256"] for row in selection}
    used_images = set()
    for row in expected:
        if not isinstance(row, Mapping):
            raise ValueError("invalid expected generation record")
        image_id = _text(row.get("reference_image_id"), "reference_image_id")
        if image_id not in selected_captions or row.get("caption_sha256") != selected_captions[image_id]:
            raise ValueError("expected caption does not match its selected reference image")
        used_images.add(image_id)
    if used_images != set(selected_captions):
        raise ValueError("expected generation records must cover all selected reference images")
    joined = validate_matched_methods(expected, generated_rows, methods)
    # Bind the image-to-caption mapping separately; the generic join hashes only
    # sample ID, caption hash and seed and deliberately ignores extra fields.
    reference_mapping_sha256 = _hash_object(sorted(
        (row["sample_id"], row["reference_image_id"], row["caption_sha256"], row["seed"])
        for row in expected))
    if not isinstance(reference_bytes, Mapping) or set(reference_bytes) != {r["image_id"] for r in selection}:
        raise ValueError("reference bytes must exactly match selected image IDs")
    if not isinstance(generated_bytes, Mapping) or set(generated_bytes) != {(r["sample_id"], r["method"]) for r in joined["rows"]}:
        raise ValueError("generated bytes must exactly match generated keys")
    real_inputs = []
    for row in selection:
        data = reference_bytes[row["image_id"]]
        verify_image_bytes(data, row["image_sha256"])
        real_inputs.append(data)
    grouped = {m: [] for m in methods}
    for row in joined["rows"]:
        data = generated_bytes[(row["sample_id"], row["method"])]
        verify_image_bytes(data, row["image_sha256"])
        grouped[row["method"]].append(data)
    real = feature_statistics(extract_features(real_inputs, extractor, metadata=metadata, mode=mode), metadata=metadata)
    scores = {}
    for method in sorted(methods):
        stats = feature_statistics(extract_features(grouped[method], extractor, metadata=metadata, mode=mode), metadata=metadata)
        scores[method] = fid_from_statistics(real, stats)
    return {"mode": "synthetic", "not_official": True,
            "caveat": "Synthetic/injected results are not research evidence; finite-sample bias is model dependent and matching counts does not remove it.",
            "reference_manifest_sha256": reference_manifest["manifest_sha256"],
            "reference_provenance": dict(provenance), "real_count": real.n,
            "generated_count_per_method": joined["count_per_method"],
            "expected_sha256": joined["expected_sha256"], "reference_mapping_sha256": reference_mapping_sha256,
            "generated_rows_sha256": joined["rows_sha256"],
            "feature_metadata": asdict(metadata), "numpy_version": np.__version__,
            "covariance": "unbiased sample covariance (n-1)", "scores": scores}
