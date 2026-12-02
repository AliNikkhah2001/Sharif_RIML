"""Kaggle preparation and artifact integrity helpers; never launches experiments.

The research-stage adapters and a hard provider-side quota stop are absent.
No config or local flag in this module authorizes or executes a real workload.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import re
import subprocess
import time

STAGES = ("pilot_joint_diagnostic", "pilot_sequential_diagnostic", "pilot_compare",
          "pilot_trajectory", "full_teacher", "mapper_train", "evaluation")
PILOT_STAGES = STAGES[:4]
GAPS = (
    "No real model/reward loader and complete independently pinned checkpoint coverage.",
    "No verified upstream equivalence, scheduler/environment lock or real gradient comparison.",
    "No stage runner with enforceable wall-time/quota limits or external GPU-memory sampling.",
    "Teacher trajectory is not resumable mid-pair; scorer isolation and timing remain unwired.",
    "Full data generation, prompt embedding, official evaluation and plot/export integration are absent.",
    "Full mapper protocol and pilot/full-run approvals are not established.",
)
_SAFE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,79}\Z")


def _safe_name(value: str) -> str:
    if not isinstance(value, str) or not _SAFE.fullmatch(value) or value in {".", ".."}:
        raise ValueError("invalid identifier")
    return value


def _positive(value, label):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"{label} must be finite and positive")


@dataclass(frozen=True)
class RunPlan:
    run_id: str
    mode: str
    stage: str
    seed: int
    wall_seconds_cap: float
    stage_seconds_cap: float
    gpu_hours_cap: float

    def validate(self):
        _safe_name(self.run_id)
        if self.mode not in {"pilot", "full"} or self.stage not in STAGES:
            raise ValueError("unknown mode or stage")
        if (self.stage in PILOT_STAGES) != (self.mode == "pilot"):
            raise ValueError("stage is incompatible with mode")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int) or self.seed < 0:
            raise ValueError("seed must be a nonnegative integer")
        for label in ("wall_seconds_cap", "stage_seconds_cap", "gpu_hours_cap"):
            _positive(getattr(self, label), label)
        if self.stage_seconds_cap > self.wall_seconds_cap:
            raise ValueError("stage cap exceeds wall cap")
        if self.wall_seconds_cap > self.gpu_hours_cap * 3600:
            raise ValueError("wall cap exceeds single-GPU quota cap")
        return self


def readiness(plan: RunPlan) -> dict:
    """Report gates, never certify readiness or initiate imports/downloads."""
    plan.validate()
    return {"ready": False, "mode": plan.mode, "stage": plan.stage,
            "approval": "not established; explicit approval of this stage and cap required",
            "gaps": list(GAPS)}


def require_stage_ready(plan: RunPlan) -> None:
    report = readiness(plan)
    raise RuntimeError("Research stage blocked: " + "; ".join(report["gaps"]))


def create_run(root: str | Path, plan: RunPlan) -> Path:
    """Create unique run layout without overwriting any prior run."""
    plan.validate()
    root = Path(root).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    run = root / plan.run_id
    run.mkdir(exist_ok=False)
    for name in ("logs", "checkpoints", "models", "plots", "outputs"):
        (run / name).mkdir()
    write_json(run / "plan.json", asdict(plan))
    write_json(run / "readiness.json", readiness(plan))
    return run


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def assert_single_gpu() -> dict:
    """Assert CUDA availability and record actual GPU 0 physical VRAM.

    Extra visible devices are not used. No inference, model loading, or allocation.
    Sampling process-external memory peaks requires separate instrumentation.
    """
    import torch
    if not torch.cuda.is_available() or torch.cuda.device_count() < 1:
        raise RuntimeError("CUDA GPU required; CPU is not a valid research run")
    props = torch.cuda.get_device_properties(0)
    return {"device_index": 0, "name": props.name, "physical_vram_bytes": props.total_memory,
            "visible_device_count": torch.cuda.device_count(), "torch": str(torch.__version__),
            "cuda_runtime": str(torch.version.cuda), "python": platform.python_version(),
            "peak_external_gpu_memory": "not measured", "peak_torch_allocated": "not measured",
            "assignment_14_gib_capacity_exceeded": props.total_memory > 14 * 1024**3}


def write_device_report(run: str | Path, device: dict) -> Path:
    """Persist a nonsecret hardware report without overwriting existing evidence."""
    required = {"device_index", "name", "physical_vram_bytes", "visible_device_count",
                "torch", "cuda_runtime", "python", "peak_external_gpu_memory",
                "peak_torch_allocated", "assignment_14_gib_capacity_exceeded"}
    if set(device) != required or device["device_index"] != 0:
        raise ValueError("invalid GPU report")
    _positive(device["physical_vram_bytes"], "physical_vram_bytes")
    target = Path(run) / "outputs" / "gpu_device.json"
    with target.open("x", encoding="utf-8") as handle:
        json.dump(device, handle, sort_keys=True, indent=2, allow_nan=False)
        handle.write("\n")
    return target


class Budget:
    """Cooperative checks at stage boundaries, not a preemptive quota control."""
    def __init__(self, plan: RunPlan, *, clock=time.monotonic):
        self.plan = plan.validate()
        self.clock = clock
        self.started = self.stage_started = clock()

    def check(self):
        now = self.clock()
        if now - self.started >= self.plan.wall_seconds_cap or now - self.stage_started >= self.plan.stage_seconds_cap:
            raise TimeoutError("cooperative time cap exceeded; external hard stop is still required")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _inventory(root: Path) -> dict:
    result = {}
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise ValueError("symlinks are not allowed in artifacts")
        if path.is_file() and path.relative_to(root).as_posix() != "manifest.json":
            result[path.relative_to(root).as_posix()] = {"sha256": sha256(path), "bytes": path.stat().st_size}
    return result


def seal_run(run: str | Path, *, source_files: list[Path], notes: str = "") -> Path:
    """Snapshot a completed/stopped run; source paths and operator notes must be nonsecret.

    Logs may contain secrets: review before sealing. A manifest proves integrity,
    not completeness, origin, checkpoint coverage, or scientific reproducibility.
    Re-seal after any change. Only intended output artifacts belong in run/.
    """
    run = Path(run).resolve(strict=True)
    sources = {}
    for path in source_files:
        path = Path(path).resolve(strict=True)
        if not path.is_file() or path.name in sources:
            raise ValueError("source files must have unique basenames")
        sources[path.name] = sha256(path)
    if not sources:
        raise ValueError("at least one source file required")
    record = {"format_version": 1, "created_utc": datetime.now(timezone.utc).isoformat(),
              "source_sha256": sources, "notes_unverified": notes,
              "limitations": "Hashes do not establish completeness, provenance or reproducibility.",
              "files": _inventory(run)}
    manifest = run / "manifest.json"
    tmp = run / ".manifest.tmp"
    write_json(tmp, record)
    os.replace(tmp, manifest)
    return manifest


def verify_run(run: str | Path) -> dict:
    root = Path(run).resolve(strict=True)
    manifest = root / "manifest.json"
    if manifest.is_symlink() or not manifest.is_file():
        raise ValueError("missing regular manifest")
    record = json.loads(manifest.read_text(encoding="utf-8"))
    if record.get("format_version") != 1 or not isinstance(record.get("files"), dict):
        raise ValueError("invalid manifest")
    actual = _inventory(root)
    if actual != record["files"]:
        raise ValueError("artifact inventory or SHA-256 mismatch")
    return {"valid": True, "file_count": len(actual), "source_hashes_verified": False}


def capture_log(run: str | Path, name: str, text: str) -> Path:
    """Persist explicit nonsecret text only; never capture environment variables."""
    _safe_name(name)
    target = Path(run) / "logs" / name
    with target.open("x", encoding="utf-8") as handle:
        handle.write(text)
    return target


def cli_command(action: str, kernel: str | None = None, destination: Path | None = None) -> list[str]:
    """Construct only read/receive commands; never push, update or delete."""
    if action == "quota":
        if kernel or destination:
            raise ValueError("quota has no kernel or destination")
        return ["kaggle", "quota"]
    if action not in {"status", "logs", "files", "output"}:
        raise ValueError("unsupported read-only action")
    if not isinstance(kernel, str) or not re.fullmatch(r"[A-Za-z0-9_-]+/[A-Za-z0-9_-]+(?:/[0-9]+)?", kernel):
        raise ValueError("kernel must be owner/slug or owner/slug/version")
    cmd = ["kaggle", "kernels", action, kernel]
    if action == "output":
        if destination is None:
            raise ValueError("explicit output destination required")
        cmd.extend(["--path", str(destination)])
    elif destination is not None:
        raise ValueError("destination only applies to output")
    return cmd


def run_cli(action: str, *, kernel: str | None = None, destination: Path | None = None):
    """Explicit user-triggered CLI read/download; never called by notebook."""
    cmd = cli_command(action, kernel, destination)
    if action == "output":
        # Download into an empty, new destination to prevent overwrites/mixing runs.
        Path(destination).mkdir(parents=True, exist_ok=False)
    return subprocess.run(cmd, check=True, text=True, capture_output=True)
