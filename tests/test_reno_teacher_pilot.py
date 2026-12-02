"""Manufactured CPU tests only; never evidence of real ReNO equivalence."""
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from reno_teacher import (REWARD_WEIGHTS, SD_TURBO_REVISION, diagnostic_gradient,
                          regularizer, run_trajectory)
from reno_pilot import (PartialTrajectoryRecorder, PilotProvenance, compare_diagnostics, compare_gradients, save_result,
                        verify_files, verify_upstream_checkout)
from safetensors import safe_open


def generator(z, prompt):
    return torch.sin(z * 0.2) + 0.5


def preprocess(x):
    return x * 1.1 - 0.2


def rewards():
    return {"HPS": lambda x, p: (x - 0.2).square().mean(),
            "ImageReward": lambda x, p: (x + 0.1).square().mean(),
            "CLIP": lambda x, p: torch.sin(x).mean(),
            "PickScore": lambda x, p: x.square().mean() * 0.7}


def upstream_style_reference(initial, prompt):
    """Independent short transcription of source trainer ordering on toys."""
    z = torch.nn.Parameter(initial.clone())
    opt = torch.optim.SGD([z], lr=5, momentum=0.9, nesterov=True)
    best = math.inf
    best_z, best_idx, trace = None, None, []
    for i in range(50):
        opt.zero_grad()
        image = preprocess(generator(z, prompt))
        values = [rewards()[name](image, prompt) for name, _ in REWARD_WEIGHTS]
        total = sum(v * w for v, (_, w) in zip(values, REWARD_WEIGHTS))
        value = total.item()
        norm = torch.linalg.vector_norm(z).to(torch.float32)
        reg = 0.01 * (0.5 * norm**2 - (z[0].numel() - 1) * torch.log(norm))
        if value < best:
            best, best_z, best_idx = value, z.detach().clone(), i
        trace.append(value)
        if i != 49:
            (total + reg.to(total.dtype)).backward()
            torch.nn.utils.clip_grad_norm_(z, 0.1)
            opt.step()
    return best_z, best_idx, z.detach(), trace


def test_joint_matches_reference_and_best_is_independent_clone():
    z = torch.tensor([[2.0, 1.0, -1.0]], dtype=torch.float64)
    ref_best, ref_index, ref_final, ref_trace = upstream_style_reference(z, "p")
    result = run_trajectory(z, "p", generator, preprocess, rewards())
    assert result.updates == 49 and len(result.trace) == 50
    assert result.best_index == ref_index
    torch.testing.assert_close(result.best_latent, ref_best)
    torch.testing.assert_close(result.final_latent, ref_final)
    torch.testing.assert_close(torch.tensor([r["weighted_reward_loss"] for r in result.trace]), torch.tensor(ref_trace))
    torch.testing.assert_close(result.initial_latent, z)
    assert result.trace[-1]["gradient_norm_before_clip"] is None
    # Image/latent snapshots are not aliases of final parameter storage.
    result.final_latent.add_(5)
    torch.testing.assert_close(result.best_latent, ref_best)


def test_best_selection_is_reward_only_not_regularized_or_final():
    # Loss has its minimum at the initial point while norm regularization drives
    # updates; its negative initial value remains strictly best.
    initial = torch.tensor([[4.0, 3.0]], dtype=torch.float64)
    fixed = generator(initial, "p").detach()
    rs = {name: (lambda x, p, fixed=fixed: (x - fixed).square().sum()) for name, _ in REWARD_WEIGHTS}
    result = run_trajectory(initial, "p", generator, lambda x: x, rs)
    assert result.best_index == 0
    assert not torch.equal(result.best_latent, result.final_latent)
    torch.testing.assert_close(result.best_latent, initial)


def test_joint_and_sequential_toy_diagnostics_and_trajectory():
    z = torch.tensor([[1.1, 0.8, -0.4]], dtype=torch.float64)
    a = diagnostic_gradient(z, "p", generator, preprocess, rewards(), mode="joint")
    b = diagnostic_gradient(z, "p", generator, preprocess, rewards(), mode="sequential")
    torch.testing.assert_close(a["image"], b["image"])
    assert a["losses"] == b["losses"]
    assert compare_diagnostics(a, b)["passes_numeric_threshold_only"]
    modified = dict(b, image=b["image"] + 1)
    with pytest.raises(ValueError, match="image"):
        compare_diagnostics(a, modified)
    modified = dict(b, losses={**b["losses"], "HPS": 0})
    with pytest.raises(ValueError, match="weighted loss"):
        compare_diagnostics(a, modified)
    joint = run_trajectory(z, "p", generator, preprocess, rewards())
    seq = run_trajectory(z, "p", generator, preprocess, rewards(), mode="sequential")
    torch.testing.assert_close(joint.final_latent, seq.final_latent, rtol=1e-6, atol=1e-6)
    assert joint.best_index == seq.best_index


def test_reject_bad_inputs_and_nonfinite():
    with pytest.raises(ValueError, match="exactly"):
        run_trajectory(torch.ones(1, 2), "p", generator, preprocess, {})
    with pytest.raises(ValueError, match="batch"):
        run_trajectory(torch.ones(2, 2), "p", generator, preprocess, rewards())
    with pytest.raises(ValueError, match="norm"):
        regularizer(torch.zeros(1, 2))
    bad = rewards(); bad["CLIP"] = lambda x, p: x.sum() * float("nan")
    with pytest.raises(ValueError, match="finite"):
        run_trajectory(torch.ones(1, 2), "p", generator, preprocess, bad)
    with pytest.raises(ValueError, match="nonzero"):
        compare_gradients(torch.zeros(2), torch.ones(2))
    with pytest.raises(ValueError, match="finite"):
        compare_gradients(torch.tensor([float('nan')]), torch.ones(1))


def test_checkpoint_hashes_and_paths(tmp_path):
    (tmp_path / "weights").write_bytes(b"example")
    digest = hashlib.sha256(b"example").hexdigest()
    verify_files(tmp_path, {"weights": digest})
    with pytest.raises(ValueError, match="mismatch"):
        verify_files(tmp_path, {"weights": "0" * 64})
    with pytest.raises(ValueError, match="empty"):
        verify_files(tmp_path, {})
    outside = tmp_path.parent / (tmp_path.name + "-outside")
    outside.write_bytes(b"example")
    with pytest.raises(ValueError, match="escapes"):
        verify_files(tmp_path, {str(outside): digest})


def test_checkout_rejects_wrong_commit(tmp_path):
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    subprocess.run(["git", "-C", str(tmp_path), "-c", "user.email=test@example.org", "-c", "user.name=Test", "commit", "--allow-empty", "-qm", "test"], check=True)
    with pytest.raises(ValueError, match="wrong upstream"):
        verify_upstream_checkout(tmp_path)


def test_partial_trajectory_records_and_failure_preserve_prior_points(tmp_path):
    z = torch.tensor([[2., 1., -1.]])
    directory = tmp_path / "partial"
    recorder = PartialTrajectoryRecorder(directory)

    def stop_after_three(snapshot):
        recorder(snapshot)
        if snapshot["row"]["index"] == 2:
            raise RuntimeError("synthetic interruption")

    with pytest.raises(RuntimeError, match="synthetic interruption"):
        run_trajectory(z, "p", generator, preprocess, rewards(), on_point=stop_after_three)
    assert sorted(p.name for p in directory.iterdir()) == [
        "point-00.safetensors", "point-01.safetensors", "point-02.safetensors"]
    with safe_open(directory / "point-02.safetensors", framework="pt", device="cpu") as record:
        metadata = json.loads(record.metadata()["record"])
        assert metadata["kind"] == "nonresumable_partial_trajectory"
        assert metadata["row"]["index"] == 2
        assert metadata["updates"] == 3
        assert 0 <= metadata["best_index"] <= 2
        torch.testing.assert_close(record.get_tensor("initial_latent"), z)
        assert torch.isfinite(record.get_tensor("current_latent_after_update")).all()
    with pytest.raises(FileExistsError):
        PartialTrajectoryRecorder(directory)


def test_partial_snapshots_do_not_alias_trajectory_state():
    z = torch.tensor([[2., 1., -1.]])
    expected = run_trajectory(z, "p", generator, preprocess, rewards())
    seen = []
    def mutate_snapshot(snapshot):
        seen.append((snapshot["row"]["index"], snapshot["updates"]))
        snapshot["best_latent"].zero_()
        snapshot["current_latent_after_update"].zero_()
        snapshot["row"]["losses"].clear()
    actual = run_trajectory(z, "p", generator, preprocess, rewards(), on_point=mutate_snapshot)
    assert seen == [(i, min(i + 1, 49)) for i in range(50)]
    torch.testing.assert_close(actual.final_latent, expected.final_latent)
    assert actual.trace == expected.trace


def test_export_is_non_overwriting_and_records_snapshots(tmp_path):
    z = torch.tensor([[2., 1., -1.]])
    result = run_trajectory(z, "synthetic prompt", generator, preprocess, rewards())
    provenance = PilotProvenance(prompt="synthetic prompt", seed=3, mode="joint", device_description="CPU synthetic fixture", physical_vram_bytes=1,
                                 software_versions={"torch": torch.__version__},
                                 model_revisions={"sd_turbo": SD_TURBO_REVISION},
                                 model_file_sha256={"fixture": "0" * 64}, scheduler_config={"fixture": True})
    path = tmp_path / "result"
    save_result(path, result, provenance)
    manifest = json.loads((path / "manifest.json").read_text())
    assert manifest["scoring_points"] == 50 and manifest["updates"] == 49
    assert manifest["best_index"] == result.best_index
    assert manifest["provenance_operator_supplied"]["verification_status"] == "unverified"
    tensors = torch.load(path / "tensors.pt", weights_only=True)
    torch.testing.assert_close(tensors["best_latent"], result.best_latent)
    with pytest.raises(FileExistsError):
        save_result(path, result, provenance)
