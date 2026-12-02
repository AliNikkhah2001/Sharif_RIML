"""CPU-only checks; invented files/digests are test doubles, not model pins."""
import hashlib
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import reno_loader_preflight as preflight


@pytest.fixture
def inventory(tmp_path, monkeypatch):
    monkeypatch.setattr(preflight, "verify_upstream_checkout", lambda _: None)
    roots, hashes = {}, {}
    for role in preflight.ROLES:
        root = tmp_path / role
        root.mkdir()
        roots[role] = root
        hashes[role] = {}
        for name in preflight.REQUIRED[role]:
            path = root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            contents = f"test double {role}/{name}".encode()
            path.write_bytes(contents)
            hashes[role][name] = hashlib.sha256(contents).hexdigest()
    revisions = {role: "a" * 40 for role in preflight.HUB_ROLES}
    revisions["sd_turbo"] = preflight.SD_TURBO_REVISION
    return roots, revisions, hashes


def check(inventory):
    return preflight.check_inventory("not-used", *inventory)


def test_complete_inventory_never_enables_real_loading(inventory):
    report = check(inventory)
    assert report.roles_checked == len(preflight.ROLES)
    assert report.files_checked == sum(map(len, inventory[2].values()))
    assert not report.load_ready
    assert len(report.blockers) >= 4
    with pytest.raises(RuntimeError, match="disabled"):
        preflight.load_real_upstream(report)


def test_checkout_failure_is_redacted(inventory, monkeypatch):
    def fail(_):
        raise RuntimeError("secret token value")
    monkeypatch.setattr(preflight, "verify_upstream_checkout", fail)
    with pytest.raises(ValueError, match="checkout verification failed") as e:
        check(inventory)
    assert "secret" not in str(e.value)
    assert e.value.__suppress_context__


@pytest.mark.parametrize("index", [0, 1, 2])
def test_missing_role_fails(inventory, index):
    del inventory[index][next(iter(inventory[index]))]
    with pytest.raises(ValueError, match="required"):
        check(inventory)


@pytest.mark.parametrize("revision", ["main", "a" * 39, "A" * 40, None])
def test_invalid_revision_fails(inventory, revision):
    inventory[1]["hps"] = revision
    with pytest.raises(ValueError, match="revisions"):
        check(inventory)


def test_sd_revision_not_substitutable(inventory):
    inventory[1]["sd_turbo"] = "b" * 40
    with pytest.raises(ValueError, match="SD-Turbo"):
        check(inventory)


@pytest.mark.parametrize("role", sorted(preflight.ROLES))
def test_missing_minimum_file_fails(inventory, role):
    del inventory[2][role][next(iter(preflight.REQUIRED[role]))]
    with pytest.raises(ValueError, match="missing"):
        check(inventory)


def test_extra_unpinned_file_and_mutation_fail(inventory):
    extra = inventory[0]["sd_turbo"] / "extra-shard.safetensors"
    extra.write_bytes(b"unknown")
    with pytest.raises(ValueError, match="incomplete"):
        check(inventory)
    inventory[2]["sd_turbo"][extra.name] = hashlib.sha256(b"unknown").hexdigest()
    assert not check(inventory).load_ready
    extra.write_bytes(b"changed")
    with pytest.raises(ValueError, match="hash mismatch"):
        check(inventory)


@pytest.mark.parametrize("name", ["../secret", "/secret", "a/../secret", "a//b", "./x", "a\\b"])
def test_paths_rejected_without_disclosing_values(inventory, name):
    inventory[2]["hps"][name] = "a" * 64
    with pytest.raises(ValueError, match="invalid inventory") as e:
        check(inventory)
    assert name not in str(e.value)


def test_symlinks_and_overlapping_roots_fail(inventory):
    (inventory[0]["hps"] / "link").symlink_to(inventory[0]["hps"] / "HPS_v2.1_compressed.pt")
    with pytest.raises(ValueError, match="symlinks"):
        check(inventory)
    (inventory[0]["hps"] / "link").unlink()
    inventory[0]["hps_tokenizer"] = inventory[0]["hps"]
    with pytest.raises(ValueError, match="disjoint"):
        check(inventory)


def test_bad_hash_and_unreadable_root_are_redacted(inventory):
    inventory[2]["hps"]["private-secret"] = "secret"
    with pytest.raises(ValueError) as error:
        check(inventory)
    assert "secret" not in str(error.value)
    del inventory[2]["hps"]["private-secret"]
    inventory[0]["hps"] = "/nonexistent/private-secret"
    with pytest.raises(ValueError) as error:
        check(inventory)
    assert "secret" not in str(error.value)
