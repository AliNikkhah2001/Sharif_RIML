"""Offline manufactured fixtures; not evidence about real ReNO or GPU runs."""
import copy
import hashlib
import json

import pytest
import torch

from src.reno_teacher import REWARD_WEIGHTS, diagnostic_gradient
from src.reno_pilot import compare_diagnostics, compare_gradients, load_diagnostic, write_diagnostic


def diagnostic(mode="joint", dtype=torch.float32):
    z = torch.tensor([[1.2, -0.8, 0.6]], dtype=dtype)
    rewards = {name: (lambda x, p, i=i: ((x + i / 10) ** 2).mean())
               for i, (name, _) in enumerate(REWARD_WEIGHTS)}
    return diagnostic_gradient(z, "synthetic", lambda x, p: torch.sin(x),
                               lambda x: x, rewards, mode=mode)


def adjust_loss(d, name, delta):
    """Construct internally consistent evidence, retaining original dtype arithmetic."""
    d = copy.deepcopy(d)
    dtype = getattr(torch, d["loss_dtypes"][name].split(".")[-1])
    d["losses"][name] = torch.tensor(d["losses"][name] + delta, dtype=dtype).item()
    terms = []
    for key, weight in REWARD_WEIGHTS:
        dtype = getattr(torch, d["loss_dtypes"][key].split(".")[-1])
        term = torch.tensor(d["losses"][key], dtype=dtype) * weight
        d["weighted_losses"][key] = term.item()
        terms.append(term)
    total = sum(terms)
    dtype = getattr(torch, d["regularizer_dtype"].split(".")[-1])
    d["weighted_reward_loss"] = total.item()
    d["objective"] = (total + torch.tensor(d["regularizer"], dtype=dtype).to(total.dtype)).item()
    return d


def test_roundtrip_and_all_gates(tmp_path):
    a, b = diagnostic(), diagnostic("sequential")
    for mode, record in (("joint", a), ("sequential", b)):
        path = tmp_path / mode
        write_diagnostic(path, record, mode=mode)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        loaded = load_diagnostic(path, expected_sha256=digest, expected_mode=mode)
        assert torch.equal(loaded["gradient"], record["gradient"])
        if mode == "joint":
            a = loaded
        else:
            b = loaded
        with pytest.raises(FileExistsError):
            write_diagnostic(path, record, mode=mode)
    report = compare_diagnostics(a, b)
    assert report["passes_numeric_threshold_only"]
    assert all(report["checks"].values())
    assert "not_trajectory_equivalence" in report["scope"]
    assert report["thresholds"] == {"atol": 1e-4, "rtol": 1e-4,
        "relative_l2_max": 1e-4, "max_absolute_max": 1e-3, "cosine_similarity_min": .9999}


def test_tolerant_losses_and_independent_failure():
    a = diagnostic()
    near = adjust_loss(a, "HPS", 1e-6)
    assert compare_diagnostics(a, near)["passes_numeric_threshold_only"]
    far = adjust_loss(a, "HPS", 0.01)
    report = compare_diagnostics(a, far)
    assert not report["passes_numeric_threshold_only"]
    assert not report["checks"]["component_losses"]
    assert not report["checks"]["weighted_contributions"]
    assert report["checks"]["relative_l2"]


def test_gradient_gates_are_all_enforced():
    a = diagnostic(dtype=torch.float64)
    b = copy.deepcopy(a)
    b["gradient"] *= 1.0002
    result = compare_diagnostics(a, b)
    assert not result["checks"]["relative_l2"]
    assert not result["passes_numeric_threshold_only"]
    b["gradient"] = -a["gradient"]
    result = compare_diagnostics(a, b)
    assert not result["checks"]["cosine_similarity"]
    assert not result["checks"]["clipped_gradient"]
    assert not result["checks"]["first_sgd_update"]
    a["gradient"] = torch.tensor([[100., 100., 100.]], dtype=torch.float64)
    b["gradient"] = torch.tensor([[100.002, 100., 100.]], dtype=torch.float64)
    result = compare_diagnostics(a, b)
    assert result["checks"]["relative_l2"]
    assert not result["checks"]["max_absolute"]
    assert not result["passes_numeric_threshold_only"]

def test_update_gate_can_fail_when_clipped_gradient_is_close():
    a = diagnostic(dtype=torch.float64)
    a["initial_latent"] = torch.full_like(a["initial_latent"], 0.001)
    a["gradient"] = torch.full_like(a["gradient"], 0.001)
    b = copy.deepcopy(a)
    b["gradient"][0, 0] += 2e-5
    report = compare_diagnostics(a, b)
    assert report["checks"]["clipped_gradient"]
    assert not report["checks"]["first_sgd_update"]
    assert not report["passes_numeric_threshold_only"]


def test_overflowing_gradient_metrics_fail_closed():
    a = torch.tensor([1e308, 1e308], dtype=torch.float64)
    with pytest.raises(ValueError, match="finite"):
        compare_gradients(a, a)


def test_strict_byte_identity_including_signed_zero():
    a = diagnostic()
    b = copy.deepcopy(a)
    a["image"][0, 0] = 0.0
    b["image"][0, 0] = -0.0
    assert torch.equal(a["image"], b["image"])
    with pytest.raises(ValueError, match="image tensor bytes"):
        compare_diagnostics(a, b)


@pytest.mark.parametrize("mutation", [
    lambda d: d.pop("regularizer"),
    lambda d: d["losses"].pop("CLIP"),
    lambda d: d["losses"].__setitem__("HPS", float("nan")),
    lambda d: d["losses"].__setitem__("HPS", True),
    lambda d: d["weighted_losses"].__setitem__("CLIP", 100),
    lambda d: d.__setitem__("objective", 100),
    lambda d: d.__setitem__("gradient", torch.zeros_like(d["gradient"])),
    lambda d: d.__setitem__("gradient", torch.ones(1, 2)),
    lambda d: d.__setitem__("gradient", torch.full_like(d["gradient"], float("inf"))),
    lambda d: d.__setitem__("image", torch.tensor([[float("inf")]])),
    lambda d: d.__setitem__("loss_dtypes", {name: "torch.int64" for name, _ in REWARD_WEIGHTS}),
])
def test_invalid_records_fail_closed(mutation):
    a = diagnostic()
    mutation(a)
    with pytest.raises(ValueError):
        compare_diagnostics(a, diagnostic())


def test_hash_mode_schema_and_duplicate_keys_rejected(tmp_path):
    path = tmp_path / "diagnostic.json"
    write_diagnostic(path, diagnostic(), mode="joint")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    with pytest.raises(ValueError, match="hash"):
        load_diagnostic(path, expected_sha256="0" * 64, expected_mode="joint")
    with pytest.raises(ValueError, match="invalid diagnostic"):
        load_diagnostic(path, expected_sha256=digest, expected_mode="sequential")
    raw = path.read_bytes().replace(b'"schema":', b'"schema":"duplicate","schema":')
    path.write_bytes(raw)
    with pytest.raises(ValueError, match="invalid diagnostic"):
        load_diagnostic(path, expected_sha256=hashlib.sha256(raw).hexdigest(), expected_mode="joint")
    data = json.loads(raw)
    data["diagnostic"]["image"]["shape"] = [100000000]
    raw = json.dumps(data).encode()
    path.write_bytes(raw)
    with pytest.raises(ValueError, match="invalid diagnostic"):
        load_diagnostic(path, expected_sha256=hashlib.sha256(raw).hexdigest(), expected_mode="joint")


def test_fp16_losses_preserve_native_rounding():
    d = diagnostic(dtype=torch.float16)
    assert compare_diagnostics(d, copy.deepcopy(d))["passes_numeric_threshold_only"]
