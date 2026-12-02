import base64
import copy
import hashlib
import json
import os
import pickle
import weakref

import pytest
import torch

from src import teacher_dataset as td


@pytest.fixture
def manifest():
    return {"source": {"revision": "fixture-v1", "files": {"prompts": "abc"}}, "prompts": [
        {"id": "p2", "text": "a blue tree", "split": "train", "noise_seeds": ["10", "2"], "group_id": "g2"},
        {"id": "p1", "text": "a red boat", "split": "train", "noise_seeds": ["4"], "group_id": "g1"},
        {"id": "p3", "text": "a silver car", "split": "validation", "noise_seeds": ["6"], "group_id": "g3"},
        {"id": "p4", "text": "a wool hat", "split": "test", "noise_seeds": ["8"], "group_id": "g4"},
    ]}


def put(root, manifest, key, **kwargs):
    z = torch.full((1, 2, 3, 4), float(int(key[1])))
    params = dict(initial_latent=z, optimized_latent=z + 1,
                  prompt_embedding=torch.tensor([[1., 2., float(sum(map(ord, key[0])))]]),
                  teacher_metadata={"best_index": 1, "updates": 49},
                  source_provenance={"revision": "synthetic"},
                  config_provenance={"config": {"mode": "test"}}, synthetic=True)
    params.update(kwargs)
    return td.write_record(root, manifest, prompt_id=key[0], seed=key[1], **params)


def fill(root, manifest):
    for key in reversed(list(td.expected_records(manifest))):
        put(root, manifest, key)


def inspect(root, manifest, **kwargs):
    return td.inspect_dataset(root, manifest, synthetic=True, **kwargs)


def test_complete_loader_order_and_metadata(tmp_path, manifest):
    fill(tmp_path, manifest)
    report = inspect(tmp_path, manifest)
    assert report["present"] == [("p1", "4"), ("p2", "2"), ("p2", "10"), ("p3", "6"), ("p4", "8")]
    assert report["metadata"][("p1", "4")]["teacher_metadata"]["best_index"] == 1
    (z, text, target), keys = td.load_mapper_tensors(tmp_path, manifest, split="train", synthetic=True)
    assert keys == report["present"][:3]
    assert z.shape == (3, 2, 3, 4) and text.shape == (3, 3)
    assert all(t.device.type == "cpu" and t.dtype == torch.float32 for t in (z, text, target))
    assert torch.equal(z[:, 0, 0, 0], torch.tensor([4., 2., 10.]))
    assert torch.equal(target, z + 1)
    reordered_dict = {key: manifest[key] for key in reversed(list(manifest))}
    assert td.load_mapper_tensors(tmp_path, reordered_dict, split="train", synthetic=True)[1] == keys
    reversed_manifest = copy.deepcopy(manifest)
    reversed_manifest["prompts"].reverse()
    with pytest.raises(ValueError, match="manifest digest"):
        td.load_mapper_tensors(tmp_path, reversed_manifest, split="train", synthetic=True)
    assert td.load_mapper_tensors(tmp_path, manifest, split="validation", synthetic=True)[1] == [("p3", "6")]
    # Exercise the real existing trainer interface, not just tensor shapes.
    from src.mapper_training import MapperTrainer, TrainingConfig
    from src.production_mappers import MapperConfig
    trainer = MapperTrainer(MapperConfig(kind="m1", channels=2, text_dim=3, width=4),
                            TrainingConfig(batch_size=2, seed=7), (z, text, target))
    assert torch.isfinite(torch.tensor(trainer.train_step()["loss"]))


def test_real_use_is_hard_disabled(tmp_path, manifest):
    with pytest.raises(PermissionError, match="independently verified"):
        put(tmp_path, manifest, ("p1", "4"), synthetic=False)
    with pytest.raises(PermissionError):
        td.inspect_dataset(tmp_path, manifest)
    with pytest.raises(PermissionError):
        td.load_mapper_tensors(tmp_path, manifest, split="train")
    with pytest.raises(PermissionError):
        put(tmp_path, manifest, ("p1", "4"), synthetic="yes")


def test_duplicate_missing_and_no_overwrite(tmp_path, manifest):
    path = put(tmp_path, manifest, ("p1", "4"))
    before = path.read_bytes()
    with pytest.raises(FileExistsError):
        put(tmp_path, manifest, ("p1", "4"))
    assert path.read_bytes() == before
    report = inspect(tmp_path, manifest, require_complete=False)
    assert report["present"] == [("p1", "4")] and len(report["missing"]) == 4
    with pytest.raises(ValueError, match="missing"):
        inspect(tmp_path, manifest)
    with pytest.raises(ValueError, match="missing"):
        td.load_mapper_tensors(tmp_path, manifest, split="train", synthetic=True)
    for key in report["missing"]:
        put(tmp_path, manifest, key)
    assert not inspect(tmp_path, manifest)["missing"]


def test_interrupted_write_before_and_after_commit(tmp_path, manifest, monkeypatch):
    original_link = td.os.link
    def fail_before(*args, **kwargs):
        raise OSError("simulated interruption")
    monkeypatch.setattr(td.os, "link", fail_before)
    with pytest.raises(OSError):
        put(tmp_path, manifest, ("p1", "4"))
    assert not inspect(tmp_path, manifest, require_complete=False)["present"]
    assert list(tmp_path.iterdir()) == []
    monkeypatch.setattr(td.os, "link", original_link)
    original_fsync = td.os.fsync
    calls = []
    def fail_after(fd):
        calls.append(fd)
        if len(calls) == 2:
            raise OSError("directory fsync interruption")
        original_fsync(fd)
    monkeypatch.setattr(td.os, "fsync", fail_after)
    with pytest.raises(OSError):
        put(tmp_path, manifest, ("p1", "4"))
    assert inspect(tmp_path, manifest, require_complete=False)["present"] == [("p1", "4")]
    with pytest.raises(FileExistsError):
        put(tmp_path, manifest, ("p1", "4"))
    (tmp_path / ".teacher-tmp-crashed").write_bytes(b"partial")
    assert inspect(tmp_path, manifest, require_complete=False)["present"] == [("p1", "4")]


def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode()


def test_all_bytes_hash_and_noncanonical_rejected(tmp_path, manifest):
    path = put(tmp_path, manifest, ("p1", "4"))
    original = path.read_bytes()
    doc = json.loads(original)
    doc["payload"]["teacher_metadata"]["best_index"] = 3
    path.write_bytes(canonical(doc))
    with pytest.raises(ValueError, match="hash"):
        inspect(tmp_path, manifest, require_complete=False)
    doc = json.loads(original)
    raw = bytearray(base64.b64decode(doc["payload"]["tensors_base64"]))
    raw[-1] ^= 1
    doc["payload"]["tensors_base64"] = base64.b64encode(raw).decode()
    doc["payload_sha256"] = hashlib.sha256(canonical(doc["payload"])).hexdigest()
    path.write_bytes(canonical(doc))
    with pytest.raises(ValueError, match="tensor hash"):
        inspect(tmp_path, manifest, require_complete=False)
    path.write_bytes(original + b" ")
    with pytest.raises(ValueError, match="canonical"):
        inspect(tmp_path, manifest, require_complete=False)
    path.write_bytes(original[:-10])
    with pytest.raises(ValueError):
        inspect(tmp_path, manifest, require_complete=False)


def test_hashes_are_not_authentication(tmp_path, manifest):
    path = put(tmp_path, manifest, ("p1", "4"))
    doc = json.loads(path.read_bytes())
    doc["payload"]["teacher_metadata"]["best_index"] = 42
    doc["payload_sha256"] = hashlib.sha256(canonical(doc["payload"])).hexdigest()
    path.write_bytes(canonical(doc))
    assert inspect(tmp_path, manifest, require_complete=False)["metadata"][("p1", "4")]["teacher_metadata"]["best_index"] == 42


@pytest.mark.parametrize("change", ["id", "seed", "text", "group", "split", "seedtype", "seedrange"])
def test_manifest_rejections(manifest, change):
    bad = copy.deepcopy(manifest)
    rows = bad["prompts"]
    if change == "id": rows[1]["id"] = rows[0]["id"]
    if change == "seed": rows[1]["noise_seeds"] = ["2"]
    if change == "text": rows[2]["text"] = "A BLUE TREE!"
    if change == "group": rows[2]["group_id"] = "g2"
    if change == "split": rows[2]["split"] = "other"
    if change == "seedtype": rows[1]["noise_seeds"] = [4]
    if change == "seedrange": rows[1]["noise_seeds"] = [str(2**64)]
    with pytest.raises(ValueError):
        td.expected_records(bad)


def test_manifest_binding_and_unexpected_entries(tmp_path, manifest):
    put(tmp_path, manifest, ("p1", "4"))
    modified = copy.deepcopy(manifest)
    modified["prompts"][1]["text"] = "different boat"
    with pytest.raises(ValueError, match="differs"):
        inspect(tmp_path, modified, require_complete=False)
    modified = copy.deepcopy(manifest)
    modified["prompts"][1]["split"] = "test"
    with pytest.raises(ValueError, match="differs"):
        inspect(tmp_path, modified, require_complete=False)
    (tmp_path / "other.json").write_text("{}")
    with pytest.raises(ValueError, match="unexpected"):
        inspect(tmp_path, manifest, require_complete=False)


@pytest.mark.parametrize("overrides", [
    {"initial_latent": torch.ones(2, 2, 3, 4)},
    {"optimized_latent": torch.ones(1, 2, 3, 5)},
    {"prompt_embedding": torch.ones(3)},
    {"prompt_embedding": torch.ones(1, 0)},
    {"initial_latent": torch.ones(1, 2, 3, 4, dtype=torch.float64)},
    {"optimized_latent": torch.full((1, 2, 3, 4), float("nan"))},
    {"prompt_embedding": torch.tensor([[float("inf")]])},
    {"teacher_metadata": {}},
    {"config_provenance": {"loss": float("nan")}},
])
def test_invalid_tensors_and_metadata(tmp_path, manifest, overrides):
    with pytest.raises(ValueError):
        put(tmp_path, manifest, ("p1", "4"), **overrides)
    assert not list(tmp_path.iterdir())


def test_duplicate_record_and_json_ambiguity(tmp_path, manifest):
    path = put(tmp_path, manifest, ("p1", "4"))
    duplicate = tmp_path / td._filename(("p2", "2"))
    duplicate.write_bytes(path.read_bytes())
    with pytest.raises(ValueError, match="differs"):
        inspect(tmp_path, manifest, require_complete=False)
    duplicate.unlink()
    path.write_bytes(b'{"payload":{},"payload":{},"payload_sha256":"x"}')
    with pytest.raises(ValueError, match="JSON"):
        inspect(tmp_path, manifest, require_complete=False)


def test_differing_record_shape(tmp_path, manifest):
    put(tmp_path, manifest, ("p1", "4"))
    put(tmp_path, manifest, ("p2", "2"), prompt_embedding=torch.ones(1, 5))
    with pytest.raises(ValueError, match="inconsistent"):
        inspect(tmp_path, manifest, require_complete=False)


def test_unsafe_paths_and_files(tmp_path, manifest):
    link = tmp_path / "link"
    root = tmp_path / "data"
    root.mkdir()
    link.symlink_to(root, target_is_directory=True)
    with pytest.raises(ValueError, match="symlink"):
        put(link, manifest, ("p1", "4"))
    outside = tmp_path / "outside"
    outside.write_text("secret")
    (root / td._filename(("p1", "4"))).symlink_to(outside)
    with pytest.raises(ValueError):
        inspect(root, manifest, require_complete=False)
    with pytest.raises(FileExistsError):
        put(root, manifest, ("p1", "4"))
    assert outside.read_text() == "secret"
    with pytest.raises(ValueError, match="absent"):
        put(root, manifest, ("../../outside", "4"))


@pytest.mark.parametrize("field", ["group", "source", "nested", "order"])
def test_complete_manifest_digest_binding(tmp_path, manifest, field):
    put(tmp_path, manifest, ("p1", "4"))
    changed = copy.deepcopy(manifest)
    if field == "group": changed["prompts"][1]["group_id"] = "new-group"
    if field == "source": changed["source"]["revision"] = "fixture-v2"
    if field == "nested": changed["prompts"][1]["source_file"] = "other.txt"
    if field == "order": changed["prompts"][0]["noise_seeds"].reverse()
    with pytest.raises(ValueError, match="manifest digest"):
        inspect(tmp_path, changed, require_complete=False)


@pytest.mark.parametrize("field", ["source_provenance", "config_provenance"])
def test_mixed_provenance_fails_inspection_and_load(tmp_path, manifest, field):
    fill(tmp_path, manifest)
    path = tmp_path / td._filename(("p2", "2"))
    doc = json.loads(path.read_bytes())
    doc["payload"][field] = {"different": "value"}
    doc["payload_sha256"] = hashlib.sha256(canonical(doc["payload"])).hexdigest()
    path.write_bytes(canonical(doc))
    with pytest.raises(ValueError, match="provenance"):
        inspect(tmp_path, manifest)
    with pytest.raises(ValueError, match="provenance"):
        td.load_mapper_tensors(tmp_path, manifest, split="train", synthetic=True)


def test_mixed_embeddings_rejected_teacher_metadata_may_vary(tmp_path, manifest):
    put(tmp_path, manifest, ("p2", "2"), teacher_metadata={"best_index": 2})
    put(tmp_path, manifest, ("p2", "10"), teacher_metadata={"best_index": 10})
    report = inspect(tmp_path, manifest, require_complete=False)
    assert report["metadata"][("p2", "2")]["teacher_metadata"] != report["metadata"][("p2", "10")]["teacher_metadata"]
    path = tmp_path / td._filename(("p2", "10"))
    path.unlink()
    put(tmp_path, manifest, ("p2", "10"), prompt_embedding=torch.tensor([[1., 2., 3.]]))
    with pytest.raises(ValueError, match="embedding"):
        inspect(tmp_path, manifest, require_complete=False)


def test_replacement_between_passes_rejected(tmp_path, manifest, monkeypatch):
    fill(tmp_path, manifest)
    path = tmp_path / td._filename(("p1", "4"))
    original_inspect = td._inspect
    def replace_after_inspect(*args, **kwargs):
        result = original_inspect(*args, **kwargs)
        doc = json.loads(path.read_bytes())
        # Even a self-consistent new envelope is not the first-pass record.
        doc["payload"]["teacher_metadata"]["best_index"] = 40
        doc["payload_sha256"] = hashlib.sha256(canonical(doc["payload"])).hexdigest()
        path.write_bytes(canonical(doc))
        return result
    monkeypatch.setattr(td, "_inspect", replace_after_inspect)
    with pytest.raises(ValueError, match="changed between"):
        td.load_mapper_tensors(tmp_path, manifest, split="train", synthetic=True)


def test_inspect_does_not_retain_tensors(tmp_path, manifest, monkeypatch):
    fill(tmp_path, manifest)
    original_read = td._read
    refs = []
    def read(*args, **kwargs):
        assert not any(ref() is not None for ref in refs)
        result = original_read(*args, **kwargs)
        refs.extend(weakref.ref(t) for t in result[1])
        return result
    monkeypatch.setattr(td, "_read", read)
    inspect(tmp_path, manifest)
    assert not any(ref() is not None for ref in refs)


def test_preflight_limits_before_tensor_copy_or_serialization(tmp_path, manifest, monkeypatch):
    monkeypatch.setattr(td, "_MAX_TENSOR_BYTES", 100)
    def prohibited(*args, **kwargs):
        raise AssertionError("oversized tensor must not be serialized")
    monkeypatch.setattr(td, "save_safetensors", prohibited)
    with pytest.raises(ValueError, match="raw size"):
        put(tmp_path, manifest, ("p1", "4"))
    assert not list(tmp_path.iterdir())


def test_record_preflight_before_serialization(tmp_path, manifest, monkeypatch):
    monkeypatch.setattr(td, "_MAX_RECORD_BYTES", 512)
    def prohibited(*args, **kwargs):
        raise AssertionError("oversized envelope must not be serialized")
    monkeypatch.setattr(td, "save_safetensors", prohibited)
    with pytest.raises(ValueError, match="record exceeds"):
        put(tmp_path, manifest, ("p1", "4"))
    assert not list(tmp_path.iterdir())


def test_loader_preflight_output_limit(tmp_path, manifest, monkeypatch):
    fill(tmp_path, manifest)
    monkeypatch.setattr(td, "_MAX_OUTPUT_BYTES", 100)
    with pytest.raises(ValueError, match="output exceeds"):
        td.load_mapper_tensors(tmp_path, manifest, split="train", synthetic=True)


def test_manifest_and_metadata_limits(tmp_path, manifest, monkeypatch):
    monkeypatch.setattr(td, "_MAX_MANIFEST_BYTES", 10)
    with pytest.raises(ValueError, match="manifest exceeds"):
        put(tmp_path, manifest, ("p1", "4"))
    monkeypatch.setattr(td, "_MAX_MANIFEST_BYTES", 100000)
    monkeypatch.setattr(td, "_MAX_METADATA_BYTES", 10)
    with pytest.raises(ValueError, match="metadata exceeds"):
        put(tmp_path, manifest, ("p1", "4"))
    assert not list(tmp_path.iterdir())


def test_v1_is_not_silently_accepted(tmp_path, manifest):
    path = put(tmp_path, manifest, ("p1", "4"))
    doc = json.loads(path.read_bytes())
    doc["payload"]["schema"] = "teacher-dataset-synthetic-v1"
    del doc["payload"]["manifest_sha256"]
    doc["payload_sha256"] = hashlib.sha256(canonical(doc["payload"])).hexdigest()
    path.write_bytes(canonical(doc))
    with pytest.raises(ValueError, match="payload"):
        inspect(tmp_path, manifest, require_complete=False)


def test_no_pickle_deserialization(tmp_path, manifest):
    sentinel = tmp_path / "executed"
    class Evil:
        def __reduce__(self):
            return (os.system, (f"touch {sentinel}",))
    path = put(tmp_path, manifest, ("p1", "4"))
    doc = json.loads(path.read_bytes())
    raw = pickle.dumps(Evil())
    doc["payload"]["tensors_base64"] = base64.b64encode(raw).decode()
    doc["payload"]["tensors_sha256"] = hashlib.sha256(raw).hexdigest()
    doc["payload_sha256"] = hashlib.sha256(canonical(doc["payload"])).hexdigest()
    path.write_bytes(canonical(doc))
    with pytest.raises(ValueError):
        inspect(tmp_path, manifest, require_complete=False)
    assert not sentinel.exists()
