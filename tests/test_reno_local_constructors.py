"""Synthetic, CPU-only contract tests. No model bytes or loaders are used."""
from dataclasses import FrozenInstanceError, replace
import hashlib
from unittest.mock import Mock

import pytest

from src import reno_loader_preflight as preflight
from src import reno_local_constructors as local


@pytest.fixture
def inputs(tmp_path, monkeypatch):
    monkeypatch.setattr(preflight, "verify_upstream_checkout", lambda _: None)
    checkout = tmp_path / "checkout"
    checkout.mkdir()
    roots, hashes = {}, {}
    for role in preflight.ROLES:
        root = tmp_path / role
        root.mkdir()
        roots[role] = root
        hashes[role] = {}
        required = preflight.REQUIRED[role] | local.EXTRA_REQUIRED.get(role, frozenset())
        for name in required:
            path = root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            data = f"synthetic {role}/{name}".encode()
            path.write_bytes(data)
            hashes[role][name] = hashlib.sha256(data).hexdigest()
    revisions = {role: "a" * 40 for role in preflight.HUB_ROLES}
    revisions["sd_turbo"] = preflight.SD_TURBO_REVISION
    return checkout, roots, revisions, hashes


def build(inputs):
    return local.create_plan(*inputs)


def mocks(plan):
    return {call.name: Mock() for call in plan.calls}


def test_contract_graph_has_explicit_paths_and_shared_dependencies(inputs):
    plan = build(inputs)
    factories = mocks(plan)
    local.exercise_contracts(plan, factories)
    root = inputs[1]
    for name, role in (("sd_turbo", "sd_turbo"), ("laion_processor", "laion_clip"),
                       ("laion_model", "laion_clip"), ("pickscore_model", "pickscore"),
                       ("bert_tokenizer", "bert_tokenizer")):
        kw = factories[name].call_args.kwargs
        assert kw["pretrained_model_name_or_path"] == str(root[role])
        assert kw["local_files_only"] is True
    for name in ("sd_turbo", "laion_model", "pickscore_model"):
        assert factories[name].call_args.kwargs["use_safetensors"] is True
    assert factories["sd_turbo"].call_args.kwargs["variant"] == "fp16"
    assert factories["sd_turbo"].call_args.kwargs["torch_dtype"] == local.RuntimeParameter("torch_dtype")
    assert factories["sd_turbo"].call_args.kwargs["memsave"] == local.RuntimeParameter("memsave")
    assert factories["hps_openclip"].call_args.kwargs == {
        "model_name": "ViT-H-14",
        "pretrained": str(root["laion_clip"] / "open_clip_pytorch_model.bin"),
        "tokenizer": local.Dependency("hps_tokenizer"),
        "device": local.RuntimeParameter("device"), "dtype": local.RuntimeParameter("torch_dtype"),
    }
    assert factories["hps_tokenizer"].call_args.kwargs["bpe_path"] == str(
        root["hps_tokenizer"] / "bpe_simple_vocab_16e6.txt.gz")
    assert factories["hps_reward"].call_args.kwargs == {
        "model": local.Dependency("hps_openclip"), "tokenizer": local.Dependency("hps_tokenizer"),
        "checkpoint": str(root["hps"] / "HPS_v2.1_compressed.pt")}
    assert factories["image_reward"].call_args.kwargs == {
        "checkpoint": str(root["image_reward"] / "ImageReward.pt"),
        "med_config": str(root["image_reward"] / "med_config.json"),
        "tokenizer": local.Dependency("bert_tokenizer"), "device": local.RuntimeParameter("device")}
    for name in ("clip_reward", "pickscore_reward"):
        assert factories[name].call_args.kwargs["processor"] == local.Dependency("laion_processor")
    assert not plan.load_ready and plan.gaps
    with pytest.raises(FrozenInstanceError):
        plan.load_ready = True
    with pytest.raises(RuntimeError, match="disabled"):
        local.load_real_upstream(plan)


@pytest.mark.parametrize("value", ["stabilityai/sd-turbo", "https://example.org/model", "./model"])
def test_online_or_relative_identifiers_fail(inputs, value):
    inputs[1]["sd_turbo"] = value
    with pytest.raises(ValueError, match="absolute"):
        build(inputs)


@pytest.mark.parametrize("role,name", [
    ("sd_turbo", "model_index.json"), ("laion_clip", "model.safetensors"),
    ("laion_clip", "preprocessor_config.json"), ("laion_clip", "open_clip_pytorch_model.bin"),
    ("pickscore", "model.safetensors"), ("hps", "HPS_v2.1_compressed.pt"),
    ("hps_tokenizer", "bpe_simple_vocab_16e6.txt.gz"),
    ("image_reward", "med_config.json"), ("image_reward", "ImageReward.pt"),
    ("bert_tokenizer", "vocab.txt"), ("bert_tokenizer", "config.json"),
])
def test_missing_resource_never_calls_any_factory(inputs, role, name):
    plan = build(inputs)
    factories = mocks(plan)
    (inputs[1][role] / name).unlink()
    with pytest.raises(ValueError):
        local.exercise_contracts(plan, factories)
    assert all(not factory.called for factory in factories.values())


def test_missing_selected_manifest_entry_even_if_file_absent(inputs):
    (inputs[1]["pickscore"] / "model.safetensors").unlink()
    del inputs[3]["pickscore"]["model.safetensors"]
    with pytest.raises(ValueError, match="constructor-selected"):
        build(inputs)


@pytest.mark.parametrize("change", ["hash", "extra", "removed", "modified"])
def test_inventory_mismatch_rejected(inputs, change):
    root = inputs[1]["hps"]
    file = root / "HPS_v2.1_compressed.pt"
    if change == "hash":
        inputs[3]["hps"][file.name] = "0" * 64
    elif change == "extra":
        (root / "extra").write_bytes(b"extra")
    elif change == "removed":
        file.unlink()
    else:
        file.write_bytes(b"different")
    with pytest.raises(ValueError):
        build(inputs)


def test_symlink_in_root_ancestor_and_inventory_fails(inputs, tmp_path):
    actual = inputs[1]["hps"]
    alias = tmp_path / "alias"
    alias.symlink_to(actual, target_is_directory=True)
    inputs[1]["hps"] = alias
    with pytest.raises(ValueError, match="symlink"):
        build(inputs)
    inputs[1]["hps"] = actual
    (actual / "link").symlink_to(actual / "HPS_v2.1_compressed.pt")
    with pytest.raises(ValueError, match="symlinks"):
        build(inputs)


def test_tampered_plan_rejected_before_any_calls(inputs):
    plan = build(inputs)
    factories = mocks(plan)
    changed = replace(plan.calls[0], kwargs=(("pretrained_model_name_or_path", "remote/name"),))
    with pytest.raises(ValueError, match="differs"):
        local.exercise_contracts(replace(plan, calls=(changed,) + plan.calls[1:]), factories)
    assert all(not factory.called for factory in factories.values())


@pytest.mark.parametrize("bad", [lambda **kwargs: None, Mock(side_effect=RuntimeError), Mock(wraps=lambda: None)])
def test_only_inert_mocks_allowed(inputs, bad):
    plan = build(inputs)
    factories = mocks(plan)
    factories["image_reward"] = bad
    with pytest.raises(ValueError, match="inert Mock"):
        local.exercise_contracts(plan, factories)
    assert not factories["sd_turbo"].called


def test_missing_factory_set_and_overlapping_roots_rejected(inputs):
    plan = build(inputs)
    factories = mocks(plan)
    del factories["image_reward"]
    with pytest.raises(ValueError, match="exact mock"):
        local.exercise_contracts(plan, factories)
    inputs[1]["hps_tokenizer"] = inputs[1]["hps"]
    with pytest.raises(ValueError, match="disjoint"):
        build(inputs)
