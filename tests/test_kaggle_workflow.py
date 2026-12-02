"""CPU-only plumbing tests; no network, Kaggle session, or GPU validation."""
import json
from pathlib import Path

import pytest

from src.kaggle_workflow import (Budget, RunPlan, capture_log, cli_command,
                                 create_run, readiness, require_stage_ready,
                                 run_cli, seal_run, verify_run, assert_single_gpu,
                                 write_device_report)


def plan(**changes):
    fields = dict(run_id="pilot-01", mode="pilot", stage="pilot_joint_diagnostic",
                  seed=1, wall_seconds_cap=120, stage_seconds_cap=60, gpu_hours_cap=0.1)
    fields.update(changes)
    return RunPlan(**fields)


def test_ready_is_blocked_even_with_valid_plan():
    assert not readiness(plan())["ready"]
    with pytest.raises(RuntimeError, match="blocked"):
        require_stage_ready(plan())
    assert not readiness(plan(mode="full", stage="mapper_train"))["ready"]


@pytest.mark.parametrize("changes", [
    {"run_id": "../escape"}, {"mode": "pilot", "stage": "full_teacher"},
    {"mode": "full", "stage": "pilot_trajectory"}, {"seed": True},
    {"wall_seconds_cap": float("nan")}, {"stage_seconds_cap": 121},
    {"gpu_hours_cap": 0.001}, {"wall_seconds_cap": 0},
])
def test_bad_plans_fail_closed(changes):
    with pytest.raises(ValueError):
        readiness(plan(**changes))


def test_cooperative_budget():
    ticks = iter([10, 69, 70])
    budget = Budget(plan(), clock=lambda: next(ticks))
    budget.check()
    with pytest.raises(TimeoutError):
        budget.check()


def test_retention_detects_modifications_missing_and_extras(tmp_path):
    run = create_run(tmp_path / "runs", plan())
    with pytest.raises(FileExistsError):
        create_run(tmp_path / "runs", plan())
    capture_log(run, "events.txt", "safe event\n")
    (run / "checkpoints" / "model.pt").write_bytes(b"synthetic checkpoint")
    source = tmp_path / "source.py"
    source.write_text("# synthetic source\n")
    manifest = seal_run(run, source_files=[source])
    assert verify_run(run)["valid"]
    data = json.loads(manifest.read_text())
    assert "checkpoints/model.pt" in data["files"]
    assert "manifest.json" not in data["files"]
    extra = run / "outputs" / "new"
    extra.write_text("unexpected")
    with pytest.raises(ValueError, match="inventory"):
        verify_run(run)
    extra.unlink()
    (run / "checkpoints" / "model.pt").write_bytes(b"changed")
    with pytest.raises(ValueError, match="inventory"):
        verify_run(run)
    (run / "checkpoints" / "model.pt").unlink()
    with pytest.raises(ValueError, match="inventory"):
        verify_run(run)


def test_symlinks_rejected(tmp_path):
    run = create_run(tmp_path, plan())
    (run / "outputs" / "link").symlink_to(tmp_path)
    source = tmp_path / "source.py"
    source.write_text("source")
    with pytest.raises(ValueError, match="symlink"):
        seal_run(run, source_files=[source])


def test_gpu_assertion_and_device_report_simulated_only(tmp_path, monkeypatch):
    import torch
    from types import SimpleNamespace
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="CUDA GPU required"):
        assert_single_gpu()
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _: SimpleNamespace(name="fake", total_memory=16 * 1024**3))
    device = assert_single_gpu()
    assert device["assignment_14_gib_capacity_exceeded"]
    run = create_run(tmp_path, plan())
    path = write_device_report(run, device)
    assert json.loads(path.read_text())["physical_vram_bytes"] == 16 * 1024**3
    with pytest.raises(FileExistsError):
        write_device_report(run, device)


def test_cli_is_allowlisted_and_download_isolated(tmp_path, monkeypatch):
    assert cli_command("status", "user/name/3") == ["kaggle", "kernels", "status", "user/name/3"]
    assert cli_command("quota") == ["kaggle", "quota"]
    for action in ("push", "update", "delete"):
        with pytest.raises(ValueError):
            cli_command(action, "user/name")
    with pytest.raises(ValueError):
        cli_command("status", "--help")
    with pytest.raises(ValueError):
        cli_command("output", "user/name")
    calls = []
    monkeypatch.setattr("src.kaggle_workflow.subprocess.run", lambda cmd, **kw: calls.append(cmd))
    target = tmp_path / "new"
    run_cli("output", kernel="user/name/3", destination=target)
    assert calls == [["kaggle", "kernels", "output", "user/name/3", "--path", str(target)]]
    with pytest.raises(FileExistsError):
        run_cli("output", kernel="user/name/3", destination=target)


def test_notebook_cells_block_without_gpu_or_workloads(tmp_path):
    nbformat = pytest.importorskip("nbformat")
    root = Path(__file__).resolve().parents[1]
    nb = nbformat.read(root / "notebooks/kaggle_research_workflow.ipynb", as_version=4)
    nbformat.validate(nb)
    assert all(not c.get("outputs", []) for c in nb.cells)
    code = [c.source for c in nb.cells if c.cell_type == "code"]
    namespace = {}
    first = code[0].replace("Path('/kaggle/input/REPLACE_WITH_REVIEWED_PROJECT')", f"Path({str(root)!r})")
    exec(compile(first, "notebook-setup", "exec"), namespace)
    # Demonstrate placeholder configuration fails, then complete a synthetic plan.
    with pytest.raises(ValueError):
        exec(compile(code[1], "notebook-plan", "exec"), namespace)
    namespace["plan"] = plan()
    namespace["assert_single_gpu"] = lambda: pytest.fail("GPU gate must not be reached")
    with pytest.raises(RuntimeError, match="blocked"):
        exec(compile(code[2], "notebook-stage", "exec"), namespace)
