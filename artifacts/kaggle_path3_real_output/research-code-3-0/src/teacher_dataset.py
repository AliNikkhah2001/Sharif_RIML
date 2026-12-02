"""Synthetic-only teacher interchange; NOT an experimental split release gate.

Requires PyTorch and safetensors. The expected prompt manifest is supplied on
*every* operation. Structural checks and hashes do not establish provenance,
semantic disjointness, independent review, or test custody. Real use is
intentionally disabled pending integration with an independently verified
review/freeze and release workflow. Never put secrets in metadata.

Schema v2 is intentionally incompatible with v1: each record binds SHA-256 of
the complete canonical JSON manifest (including list order, group and source
fields). No implicit v1 migration exists. All records in a valid dataset must
share exact canonical source/config provenance, tensor shapes and dtypes, and
bit-identical prompt embeddings across seeds of a prompt. Source/config equality
means canonical JSON byte equality (not semantic equivalence); the embedding
policy is always fixed, not configurable. Teacher metadata is sample-specific.
Writes validate individual records; dataset-wide invariants are enforced on
inspection/loading, so inspect after writes before resuming.

Limits: 4096 expected pairs, 8 MiB canonical manifest, 16 KiB combined metadata
per record, 32 MiB raw tensor bytes per record, 64 MiB serialized record, and
256 MiB returned mapper tensors. Inspection retains keys, hashes and metadata,
not the dataset tensors. Loading uses two bounded passes and preallocated output;
second-pass bytes must match the first-pass verified file hash. Memory still
includes transient serialization/parsing copies and the caller's manifest.

Each record is fsynced and exclusively hard-linked from a same-directory temp
file; a crash leaves a complete record or an ignorable temporary file. This
assumes a trusted private local directory and atomic hard links/fsync. Concurrent
hostile filesystem mutation is out of scope. Hashes are not authentication and
cannot establish provenance, split review, or correctness.
"""
from __future__ import annotations

import base64
import binascii
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import tempfile

import torch
from safetensors import SafetensorError
from safetensors.torch import load as load_safetensors, save as save_safetensors

try:
    from .t2i_prompt_manifest import normalize
except ImportError:
    from t2i_prompt_manifest import normalize

_SCHEMA = "teacher-dataset-synthetic-v2"
_SPLITS = ("train", "validation", "test")
_MAX_RECORD_BYTES = 64 * 1024 * 1024
_MAX_TENSOR_BYTES = 32 * 1024 * 1024
_MAX_METADATA_BYTES = 16 * 1024
_MAX_MANIFEST_BYTES = 8 * 1024 * 1024
_MAX_RECORDS = 4096
_MAX_OUTPUT_BYTES = 256 * 1024 * 1024
_SEED = re.compile(r"0|[1-9][0-9]{0,19}\Z")
_FILENAME = re.compile(r"[0-9a-f]{64}\.json\Z")


def _json(value):
    try:
        return json.dumps(value, sort_keys=True, separators=(",", ":"),
                          ensure_ascii=False, allow_nan=False).encode("utf-8")
    except (TypeError, ValueError, UnicodeError) as exc:
        raise ValueError("metadata must be finite JSON") from exc


def _hash(data):
    return hashlib.sha256(data).hexdigest()


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON key")
        result[key] = value
    return result


def _parse(data):
    try:
        return json.loads(data, object_pairs_hook=_unique_object,
                          parse_constant=lambda _: (_ for _ in ()).throw(ValueError("nonfinite JSON")))
    except (ValueError, UnicodeError, RecursionError) as exc:
        raise ValueError("invalid JSON record") from exc


def _seed(value):
    if not isinstance(value, str) or not _SEED.fullmatch(value) or int(value) >= 2**64:
        raise ValueError("seed must be canonical unsigned 64-bit decimal string")
    return value


def expected_records(manifest):
    """Expand manifest prompt rows into exact keys; NOT a split validation.

    Accepts the existing manifest's ``prompts`` shape: id, text, split and
    noise_seeds. Rejects duplicate IDs, seeds, and normalized cross-split text.
    Checks cannot detect semantic leakage or certify source/review provenance.
    """
    if not isinstance(manifest, dict) or not isinstance(manifest.get("prompts"), list) or not manifest["prompts"]:
        raise ValueError("nonempty expected manifest prompts required")
    entries, ids, seeds, texts, groups = {}, set(), set(), {}, {}
    for row in manifest["prompts"]:
        if not isinstance(row, dict):
            raise ValueError("malformed prompt")
        ident, text, split, noises = (row.get(k) for k in ("id", "text", "split", "noise_seeds"))
        if not isinstance(ident, str) or not ident.strip() or not isinstance(text, str) or not text.strip() or not normalize(text):
            raise ValueError("nonempty prompt id and text required")
        if split not in _SPLITS or not isinstance(noises, list) or not noises:
            raise ValueError("invalid split or missing seeds")
        if ident in ids:
            raise ValueError("duplicate prompt id")
        ids.add(ident)
        norm = normalize(text)
        if norm in texts:
            raise ValueError("duplicate normalized prompt or cross-split leakage")
        texts[norm] = split
        if "group_id" in row:
            group = row["group_id"]
            if not isinstance(group, str) or not group:
                raise ValueError("invalid group id")
            if group in groups and groups[group] != split:
                raise ValueError("group leakage across splits")
            groups[group] = split
        for seed in noises:
            _seed(seed)
            if seed in seeds:
                raise ValueError("duplicate seed")
            seeds.add(seed)
            entries[(ident, seed)] = {"prompt_id": ident, "prompt": text, "split": split, "seed": seed}
            if len(entries) > _MAX_RECORDS:
                raise ValueError("manifest exceeds record count limit")
    return entries


def _manifest(manifest):
    entries = expected_records(manifest)
    encoded = _json(manifest)
    if len(encoded) > _MAX_MANIFEST_BYTES:
        raise ValueError("manifest exceeds size limit")
    return entries, _hash(encoded)


def _filename(key):
    return _hash(_json(list(key))) + ".json"


def _root(path):
    path = Path(path).absolute()
    # No relative record names are accepted anywhere; reject symlink ancestors.
    for part in (path, *path.parents):
        if part.is_symlink():
            raise ValueError("symlink dataset path is unsafe")
    if not path.is_dir():
        raise ValueError("dataset root must be an existing directory")
    return path


def _synthetic(synthetic):
    if synthetic is not True:
        raise PermissionError("real use disabled: independently verified split review and release integration required")


def _tensor_preflight(initial, optimized, embedding):
    data = (initial, optimized, embedding)
    if any(not isinstance(x, torch.Tensor) or x.layout != torch.strided or x.dtype != torch.float32 for x in data):
        raise ValueError("all tensors must be dense float32")
    if initial.ndim != 4 or initial.shape[0] != 1 or min(initial.shape) < 1 or optimized.shape != initial.shape:
        raise ValueError("latents must share nonempty [1,C,H,W] shape")
    if embedding.ndim != 2 or embedding.shape[0] != 1 or embedding.shape[1] < 1:
        raise ValueError("embedding must be nonempty [1,D]")
    size = sum(x.numel() * x.element_size() for x in data)
    if size > _MAX_TENSOR_BYTES:
        raise ValueError("tensors exceed raw size limit")
    return size


def _tensors(initial, optimized, embedding):
    _tensor_preflight(initial, optimized, embedding)
    data = (initial, optimized, embedding)
    if any(not torch.isfinite(x).all().item() for x in data):
        raise ValueError("tensors must be finite")
    return tuple(x.detach().to("cpu").contiguous().clone() for x in data)


def _metadata(value, name):
    if not isinstance(value, dict) or not value or any(not isinstance(k, str) for k in value):
        raise ValueError(f"{name} must be a nonempty JSON object")
    # Roundtrip also snapshots caller-owned nested structures.
    return _parse(_json(value))


def write_record(root, manifest, *, prompt_id, seed, initial_latent, optimized_latent,
                 prompt_embedding, teacher_metadata, source_provenance, config_provenance,
                 synthetic=False):
    """Publish one immutable synthetic record, or reject an existing key.

    Resume by calling ``inspect_dataset(..., require_complete=False)`` and
    writing only missing keys; never overwrite an existing file, even if equal.
    The optimized target is caller-supplied (e.g. TeacherResult.best_latent).
    """
    _synthetic(synthetic)
    root = _root(root)
    entries, manifest_sha256 = _manifest(manifest)
    if not isinstance(prompt_id, str):
        raise ValueError("invalid prompt id")
    _seed(seed)
    key = (prompt_id, seed)
    if key not in entries:
        raise ValueError("key absent from expected manifest")
    metadata = {"teacher_metadata": _metadata(teacher_metadata, "teacher_metadata"),
                "source_provenance": _metadata(source_provenance, "source_provenance"),
                "config_provenance": _metadata(config_provenance, "config_provenance")}
    metadata_bytes = len(_json(metadata))
    if metadata_bytes > _MAX_METADATA_BYTES:
        raise ValueError("metadata exceeds size limit")
    tensor_bytes = _tensor_preflight(initial_latent, optimized_latent, prompt_embedding)
    # Conservative bound for the safetensors header and JSON envelope, before
    # cloning or serialization. The exact serialized size is checked below too.
    if 4 * ((tensor_bytes + 4096 + 2) // 3) + metadata_bytes + len(_json(entries[key])) + 2048 > _MAX_RECORD_BYTES:
        raise ValueError("record exceeds size limit")
    z, target, text = _tensors(initial_latent, optimized_latent, prompt_embedding)
    tensors = save_safetensors({"initial_latent": z, "optimized_latent": target, "prompt_embedding": text})
    payload = {"schema": _SCHEMA, "manifest_sha256": manifest_sha256, "record": entries[key],
               **metadata, "tensors_sha256": _hash(tensors),
               "tensors_base64": base64.b64encode(tensors).decode("ascii")}
    envelope = {"payload": payload, "payload_sha256": _hash(_json(payload))}
    data = _json(envelope)
    if len(data) > _MAX_RECORD_BYTES:
        raise ValueError("record exceeds size limit")
    destination = root / _filename(key)
    fd, tmp = tempfile.mkstemp(prefix=".teacher-tmp-", dir=root)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.link(tmp, destination, follow_symlinks=False)  # atomic exclusive commit
        directory_fd = os.open(root, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    finally:
        os.unlink(tmp)
    return destination


def _read(path, *, expected_file_hash=None):
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    try:
        fd = os.open(path, flags)
        with os.fdopen(fd, "rb") as stream:
            info = os.fstat(stream.fileno())
            if not stat.S_ISREG(info.st_mode) or info.st_size > _MAX_RECORD_BYTES:
                raise ValueError("record is not a bounded regular file")
            data = stream.read(_MAX_RECORD_BYTES + 1)
        if len(data) > _MAX_RECORD_BYTES:
            raise ValueError("record exceeds size limit")
        file_hash = _hash(data)
        if expected_file_hash is not None and file_hash != expected_file_hash:
            raise ValueError("record changed between verification and loading")
        envelope = _parse(data)
        if data != _json(envelope):
            raise ValueError("record must use canonical JSON encoding")
        if not isinstance(envelope, dict) or set(envelope) != {"payload", "payload_sha256"}:
            raise ValueError("invalid envelope")
        p = envelope["payload"]
        if not isinstance(p, dict) or set(p) != {"schema", "manifest_sha256", "record", "teacher_metadata", "source_provenance", "config_provenance", "tensors_sha256", "tensors_base64"}:
            raise ValueError("invalid payload")
        if envelope["payload_sha256"] != _hash(_json(p)) or p["schema"] != _SCHEMA:
            raise ValueError("payload hash or schema mismatch")
        metadata = {field: _metadata(p[field], field) for field in
                    ("teacher_metadata", "source_provenance", "config_provenance")}
        if len(_json(metadata)) > _MAX_METADATA_BYTES:
            raise ValueError("metadata exceeds size limit")
        raw = base64.b64decode(p["tensors_base64"], validate=True)
        if p["tensors_sha256"] != _hash(raw):
            raise ValueError("tensor hash mismatch")
        tensors = load_safetensors(raw)
        if set(tensors) != {"initial_latent", "optimized_latent", "prompt_embedding"}:
            raise ValueError("unexpected tensor names")
        z, target, text = _tensors(tensors["initial_latent"], tensors["optimized_latent"], tensors["prompt_embedding"])
        return p, (z, target, text), file_hash
    except (OSError, TypeError, KeyError, binascii.Error, OverflowError, RuntimeError, SafetensorError) as exc:
        raise ValueError(f"invalid record {path.name}: {exc}") from exc


def _inspect(root, entries, manifest_sha256, require_complete):
    expected_files = {_filename(k): k for k in entries}
    hashes, details, shapes, common, prompt_hashes = {}, {}, None, None, {}
    for path in root.iterdir():
        if path.name.startswith(".teacher-tmp-"):
            if path.is_symlink() or not path.is_file():
                raise ValueError("unsafe temporary entry")
            continue
        if not _FILENAME.fullmatch(path.name) or path.name not in expected_files:
            raise ValueError("unexpected dataset entry")
        key = expected_files[path.name]
        payload, tensors, file_hash = _read(path)
        if payload["record"] != entries[key]:
            raise ValueError("record differs from expected prompt, seed or split")
        if payload["manifest_sha256"] != manifest_sha256:
            raise ValueError("record differs from expected manifest digest")
        current = tuple((tuple(x.shape), x.dtype) for x in tensors)
        if shapes is not None and current != shapes:
            raise ValueError("inconsistent tensor shapes or dtypes")
        shapes = current
        provenance = _json([payload["source_provenance"], payload["config_provenance"]])
        if common is not None and common != provenance:
            raise ValueError("inconsistent source or config provenance")
        common = provenance
        embedding_hash = _hash(tensors[2].view(torch.uint8).numpy().tobytes())
        if key[0] in prompt_hashes and prompt_hashes[key[0]] != embedding_hash:
            raise ValueError("inconsistent prompt embedding across seeds")
        prompt_hashes[key[0]] = embedding_hash
        hashes[key] = file_hash
        details[key] = {k: payload[k] for k in ("teacher_metadata", "source_provenance", "config_provenance", "tensors_sha256")}
        del tensors, payload
    order = lambda key: (key[0], int(key[1]))
    missing = sorted(set(entries) - set(hashes), key=order)
    if require_complete and missing:
        raise ValueError(f"missing {len(missing)} expected records")
    return {"present": sorted(hashes, key=order), "missing": missing, "metadata": details}, hashes, shapes


def inspect_dataset(root, manifest, *, synthetic=False, require_complete=True):
    """Verify bytes and dataset invariants, without retaining tensor data.

    Returns sorted present/missing keys and operator-supplied metadata, never a
    review or split-validity assertion. Partial inspection supports resumption.
    """
    _synthetic(synthetic)
    entries, digest = _manifest(manifest)
    return _inspect(_root(root), entries, digest, require_complete)[0]


def load_mapper_tensors(root, manifest, *, split, synthetic=False):
    """Return ((z, embedding, target), ordered keys), all on CPU float32.

    Requires the complete expected dataset and returns exactly one split. Every
    loaded record is rechecked against its first-pass byte hash and manifest.
    Output is capped at 256 MiB; test custody remains a separate gate.
    """
    _synthetic(synthetic)
    if split not in _SPLITS:
        raise ValueError("choose exactly one split")
    root = _root(root)
    entries, digest = _manifest(manifest)
    report, hashes, shapes = _inspect(root, entries, digest, True)
    keys = [k for k in report["present"] if entries[k]["split"] == split]
    if not keys:
        raise ValueError("requested split has no records")
    sizes = [torch.Size(shape).numel() * 4 for shape, _ in shapes]
    if sum(sizes) * len(keys) > _MAX_OUTPUT_BYTES:
        raise ValueError("mapper output exceeds size limit")
    z = torch.empty((len(keys), *shapes[0][0][1:]), dtype=torch.float32)
    target = torch.empty_like(z)
    text = torch.empty((len(keys), *shapes[2][0][1:]), dtype=torch.float32)
    for index, key in enumerate(keys):
        payload, tensors, _ = _read(root / _filename(key), expected_file_hash=hashes[key])
        if payload["manifest_sha256"] != digest or payload["record"] != entries[key]:
            raise ValueError("loaded record differs from expected manifest")
        z[index].copy_(tensors[0][0])
        target[index].copy_(tensors[1][0])
        text[index].copy_(tensors[2][0])
    return (z, text, target), keys
