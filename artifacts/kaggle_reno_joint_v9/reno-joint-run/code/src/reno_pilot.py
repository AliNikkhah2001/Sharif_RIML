"""Read-only source checks and comparison utilities for a future ReNO pilot.

This module does not download models, launch a session or verify that injected
models actually came from recorded checkpoints. Real model provenance must be
independently established before calling the resulting artifacts reproducible.
"""
from dataclasses import asdict, dataclass
from collections.abc import Mapping
from numbers import Real
import base64
import binascii
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile

import torch
from safetensors.torch import save as save_safetensors

try:
    from .reno_teacher import RENO_COMMIT, SD_TURBO_REVISION, REWARD_WEIGHTS, TeacherResult
except ImportError:
    from reno_teacher import RENO_COMMIT, SD_TURBO_REVISION, REWARD_WEIGHTS, TeacherResult


def verify_upstream_checkout(path: str | Path) -> None:
    """Reject wrong commits, tracked modifications, and untracked Python files."""
    root = Path(path).resolve(strict=True)
    def git(*args):
        return subprocess.check_output(["git", "-C", str(root), *args], text=True).strip()
    if Path(git("rev-parse", "--show-toplevel")).resolve() != root:
        raise ValueError("upstream path must be the checkout root")
    if git("rev-parse", "HEAD") != RENO_COMMIT:
        raise ValueError("wrong upstream ReNO commit")
    if git("status", "--porcelain", "--untracked-files=all"):
        raise ValueError("upstream checkout must be clean")
    # Ignored Python files can still shadow imports; require an isolated checkout.
    ignored = git("ls-files", "--others", "--ignored", "--exclude-standard")
    if any(line.endswith((".py", ".so", ".pth")) or
           (line.endswith(".pyc") and "__pycache__/" not in line)
           for line in ignored.splitlines()):
        raise ValueError("ignored executable files in upstream checkout")


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_files(root: str | Path, expected: dict[str, str]) -> None:
    """Verify named checkpoint/config files against independently pinned hashes.

    The caller must supply the complete expected file list for each model; this
    function checks neither coverage nor how model loaders resolve files.
    """
    root = Path(root).resolve(strict=True)
    if not expected:
        raise ValueError("checkpoint hash manifest must not be empty")
    for name, digest in expected.items():
        if not isinstance(name, str) or not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
            raise ValueError("expected lowercase sha256 for every file")
        target = (root / name).resolve(strict=True)
        if not target.is_relative_to(root) or not target.is_file():
            raise ValueError("checkpoint path escapes root or is not a file")
        if sha256_file(target) != digest:
            raise ValueError(f"checkpoint hash mismatch: {name}")


def compare_gradients(joint: torch.Tensor, sequential: torch.Tensor) -> dict:
    """Compare only the three gradient gates, not the full diagnostic gate."""
    if not isinstance(joint, torch.Tensor) or not isinstance(sequential, torch.Tensor):
        raise TypeError("gradients must be tensors")
    if any(t.device.type != "cpu" or t.layout != torch.strided or not t.is_floating_point() for t in (joint, sequential)):
        raise ValueError("gradients must be dense floating-point CPU tensors")
    if joint.shape != sequential.shape or joint.numel() == 0:
        raise ValueError("gradients must have the same nonempty shape")
    a = joint.detach().to(dtype=torch.float64).flatten()
    b = sequential.detach().to(dtype=torch.float64).flatten()
    if not torch.isfinite(a).all() or not torch.isfinite(b).all():
        raise ValueError("gradients must be finite")
    norm_a, norm_b = a.norm().item(), b.norm().item()
    if norm_a == 0 or norm_b == 0:
        raise ValueError("both gradients must be nonzero")
    if not math.isfinite(norm_a) or not math.isfinite(norm_b):
        raise ValueError("gradient norms must be finite")
    diff = a - b
    relative = diff.norm().item() / norm_a
    cosine = torch.dot(a / norm_a, b / norm_b).item()
    maximum = diff.abs().max().item()
    if not all(math.isfinite(v) for v in (relative, cosine, maximum)):
        raise ValueError("gradient comparison metrics must be finite")
    return {"relative_l2": relative, "max_absolute": maximum,
            "cosine_similarity": cosine, "relative_l2_limit": _RELATIVE_L2,
            "passes_gradient_thresholds_only": relative <= _RELATIVE_L2 and maximum <= _MAX_ABSOLUTE and cosine >= _MIN_COSINE}


# Fixed numerical gates from research/notes/pilot-plan.md; deliberately not configurable.
_ATOL = 1e-4
_RTOL = 1e-4
_RELATIVE_L2 = 1e-4
_MAX_ABSOLUTE = 1e-3
_MIN_COSINE = 0.9999
_FLOAT_DTYPES = {str(dtype): dtype for dtype in
                 (torch.float16, torch.bfloat16, torch.float32, torch.float64)}


def _cpu_tensor(value, label):
    if not isinstance(value, torch.Tensor) or value.device.type != "cpu":
        raise ValueError(f"{label} must be a CPU tensor")
    if value.layout != torch.strided or not value.is_floating_point() or value.dtype not in _FLOAT_DTYPES.values():
        raise ValueError(f"{label} must be a dense floating-point tensor")
    if not value.numel() or not torch.isfinite(value).all():
        raise ValueError(f"{label} must be nonempty and finite")
    return value.detach().contiguous()


def _number(value, label):
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
        raise ValueError(f"{label} must be a finite real scalar")
    return float(value)


def _close(a, b):
    # The joint diagnostic is the reference for the asymmetric rtol term.
    return abs(a - b) <= _ATOL + _RTOL * abs(a)


def _validate_diagnostic(record, label):
    if not isinstance(record, Mapping):
        raise ValueError(f"{label} diagnostic must be a mapping")
    required = {"initial_latent", "image", "gradient", "losses", "loss_dtypes",
                "regularizer_dtype", "weighted_losses", "weighted_reward_loss",
                "regularizer", "objective"}
    if set(record) != required:
        raise ValueError(f"{label} diagnostic fields are incomplete or unexpected")
    tensors = {key: _cpu_tensor(record[key], f"{label} {key}")
               for key in ("initial_latent", "image", "gradient")}
    latent, image, gradient = (tensors[key] for key in ("initial_latent", "image", "gradient"))
    if latent.ndim < 2 or latent.shape[0] != 1 or image.ndim < 2 or image.shape[0] != 1:
        raise ValueError(f"{label} latent and image must have batch size one")
    if gradient.shape != latent.shape or gradient.dtype != latent.dtype:
        raise ValueError(f"{label} gradient shape and dtype must match latent")
    names = {name for name, _ in REWARD_WEIGHTS}
    for key in ("losses", "loss_dtypes", "weighted_losses"):
        if not isinstance(record[key], Mapping) or set(record[key]) != names:
            raise ValueError(f"{label} {key} must contain exactly four rewards")
    dtype_names = list(record["loss_dtypes"].values()) + [record["regularizer_dtype"]]
    if any(not isinstance(name, str) or name not in _FLOAT_DTYPES for name in dtype_names):
        raise ValueError(f"{label} loss and regularizer dtypes must be supported floating types")
    losses = {name: _number(record["losses"][name], f"{label} {name} loss") for name in names}
    weights = {name: _number(record["weighted_losses"][name], f"{label} {name} weighted loss") for name in names}
    reg = _number(record["regularizer"], f"{label} regularizer")
    total = _number(record["weighted_reward_loss"], f"{label} weighted reward loss")
    objective = _number(record["objective"], f"{label} objective")
    # Reproduce the scalar tensor dtype and operation order, including rounding;
    # otherwise legitimate FP16 weighted losses can appear internally inconsistent.
    terms = []
    for name, weight in REWARD_WEIGHTS:
        term = torch.tensor(losses[name], dtype=_FLOAT_DTYPES[record["loss_dtypes"][name]]) * weight
        if not torch.isfinite(term) or term.item() != weights[name]:
            raise ValueError(f"{label} {name} weighted loss is inconsistent with its loss and fixed weight")
        terms.append(term)
    reconstructed = sum(terms)
    reg_tensor = torch.tensor(reg, dtype=_FLOAT_DTYPES[record["regularizer_dtype"]])
    reconstructed_objective = reconstructed + reg_tensor.to(reconstructed.dtype)
    if not torch.isfinite(reconstructed) or not torch.isfinite(reconstructed_objective):
        raise ValueError(f"{label} reconstructed objective is nonfinite")
    if reconstructed.item() != total or reconstructed_objective.item() != objective:
        raise ValueError(f"{label} weighted reward loss or objective is inconsistent")
    return tensors, losses, weights, total, reg, objective


def _simulated_first_step(latent, gradient):
    # Match the actual candidate PyTorch SGD/clip operations and original dtype.
    # This is the first step with an empty momentum buffer, not a later update.
    parameter = torch.nn.Parameter(latent.clone())
    parameter.grad = gradient.clone()
    torch.nn.utils.clip_grad_norm_(parameter, 0.1, error_if_nonfinite=True)
    clipped = parameter.grad.detach().clone()
    optimizer = torch.optim.SGD([parameter], lr=5, momentum=0.9, nesterov=True)
    optimizer.step()
    if not torch.isfinite(clipped).all() or not torch.isfinite(parameter).all():
        raise ValueError("simulated clipped gradient or update is nonfinite")
    return clipped.to(torch.float64), parameter.detach().to(torch.float64)


def compare_diagnostics(joint: dict, sequential: dict) -> dict:
    """Apply the fixed one-point pilot numerical gates to two CPU diagnostics.

    Inputs follow ``reno_teacher.diagnostic_gradient``; legacy incomplete records
    are rejected. Values are compared after validation; invalid evidence raises,
    while valid disagreements return a failing report. Byte identity refers to
    canonical tensor bytes, not serialized files: independently verify saved file
    hashes, provenance, prompt/seed, model identity, loss signs and process
    isolation externally. One-point agreement is not trajectory equivalence.
    """
    ja, jl, jw, jt, jr, jo = _validate_diagnostic(joint, "joint")
    sa, sl, sw, st, sr, so = _validate_diagnostic(sequential, "sequential")
    for key in ("initial_latent", "image"):
        a, b = ja[key], sa[key]
        if a.dtype != b.dtype or a.shape != b.shape or a.view(torch.uint8).numpy().tobytes() != b.view(torch.uint8).numpy().tobytes():
            raise ValueError(f"{key} tensor bytes must be identical across modes")
    if ja["gradient"].shape != sa["gradient"].shape or ja["gradient"].dtype != sa["gradient"].dtype:
        raise ValueError("gradient shapes and dtypes must match")
    grad = compare_gradients(ja["gradient"], sa["gradient"])
    clipped_a, update_a = _simulated_first_step(ja["initial_latent"], ja["gradient"])
    clipped_b, update_b = _simulated_first_step(sa["initial_latent"], sa["gradient"])
    checks = {
        "loss_dtypes": joint["loss_dtypes"] == sequential["loss_dtypes"] and joint["regularizer_dtype"] == sequential["regularizer_dtype"],
        "component_losses": all(_close(jl[name], sl[name]) for name, _ in REWARD_WEIGHTS),
        "weighted_contributions": all(_close(jw[name], sw[name]) for name, _ in REWARD_WEIGHTS),
        "weighted_reward_loss": _close(jt, st), "regularizer": _close(jr, sr),
        "objective": _close(jo, so),
        "relative_l2": grad["relative_l2"] <= _RELATIVE_L2,
        "max_absolute": grad["max_absolute"] <= _MAX_ABSOLUTE,
        "cosine_similarity": grad["cosine_similarity"] >= _MIN_COSINE,
        "clipped_gradient": bool(torch.isclose(clipped_b, clipped_a, atol=_ATOL, rtol=_RTOL).all()),
        "first_sgd_update": bool(torch.isclose(update_b, update_a, atol=_ATOL, rtol=_RTOL).all()),
    }
    loss_details = {name: {"joint": jl[name], "sequential": sl[name],
                           "component_passes": _close(jl[name], sl[name]),
                           "joint_weighted": jw[name], "sequential_weighted": sw[name],
                           "weighted_passes": _close(jw[name], sw[name])}
                    for name, _ in REWARD_WEIGHTS}
    return {"scope": "one_point_numerical_comparison_only_not_trajectory_equivalence",
            "passes_numeric_threshold_only": all(checks.values()), "checks": checks,
            "loss_details": loss_details,
            "gradient_metrics": {key: grad[key] for key in ("relative_l2", "max_absolute", "cosine_similarity")},
            "clipped_gradient_max_absolute": (clipped_a - clipped_b).abs().max().item(),
            "first_sgd_update_max_absolute": (update_a - update_b).abs().max().item(),
            "thresholds": {"atol": _ATOL, "rtol": _RTOL, "relative_l2_max": _RELATIVE_L2,
                           "max_absolute_max": _MAX_ABSOLUTE, "cosine_similarity_min": _MIN_COSINE},
            "limitations": ["Saved-file identity, hashes and provenance are external gates.",
                            "Loss signs, preprocessing and model identity require independent verification.",
                            "CPU simulation assumes the first SGD step and empty momentum state; GPU rounding can differ.",
                            "A one-point comparison does not establish trajectory equivalence."]}


class PartialTrajectoryRecorder:
    """Persist per-point, non-resumable evidence in a new private directory.

    Files contain CPU snapshots and JSON metadata in a single safetensors record.
    The caller must establish durable output storage and export files while the
    session is alive. File fsync and atomic links do not prove remote retention,
    provenance, quota control or optimizer-state resumability. Use a trusted
    local filesystem that supports hard links; never include secrets.
    """

    def __init__(self, directory: str | Path):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=False)
        self.next_index = 0

    def __call__(self, snapshot: dict) -> None:
        row = snapshot["row"]
        index = row["index"]
        if type(index) is not int or index != self.next_index or not 0 <= index < 50:
            raise ValueError("partial trajectory points must be ordered and unique")
        updates = snapshot["updates"]
        best_index = snapshot["best_index"]
        if type(updates) is not int or updates != min(index + 1, 49):
            raise ValueError("partial trajectory update count inconsistent")
        if type(best_index) is not int or not 0 <= best_index <= index:
            raise ValueError("invalid partial trajectory best index")
        names = ("current_latent_after_update", "best_latent", "best_image",
                 "initial_latent", "initial_image")
        tensors = {}
        for name in names:
            value = snapshot[name]
            if not isinstance(value, torch.Tensor) or value.device.type != "cpu" or not value.is_floating_point() or not torch.isfinite(value).all():
                raise ValueError(f"{name} must be a finite CPU floating-point tensor")
            tensors[name] = value.detach().contiguous()
        record = {"format_version": 1, "kind": "nonresumable_partial_trajectory",
                  "row": row, "updates": updates, "best_index": best_index}
        metadata = json.dumps(record, sort_keys=True, allow_nan=False, separators=(",", ":"))
        data = save_safetensors(tensors, metadata={"record": metadata})
        temp_name = None
        try:
            with tempfile.NamedTemporaryFile(dir=self.directory, prefix=".partial-", delete=False) as tmp:
                temp_name = tmp.name
                tmp.write(data)
                tmp.flush()
                os.fsync(tmp.fileno())
            os.link(temp_name, self.directory / f"point-{index:02d}.safetensors")
            self.next_index += 1
        finally:
            if temp_name is not None:
                os.unlink(temp_name)


_DIAGNOSTIC_SCHEMA = "reno-one-point-diagnostic-v1"
_MAX_DIAGNOSTIC_BYTES = 32 * 1024 * 1024


def _reject_duplicate_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON key")
        result[key] = value
    return result


def write_diagnostic(path: str | Path, record: dict, *, mode: str) -> None:
    """Write a bounded, non-overwriting, pickle-free CPU diagnostic JSON file.

    Hash this file separately and store its digest in a trusted inventory. This
    format intentionally carries no provenance or approval assertions.
    """
    if mode not in ("joint", "sequential"):
        raise ValueError("invalid diagnostic mode")
    tensors, *_ = _validate_diagnostic(record, mode)
    payload = dict(record)
    for key, tensor in tensors.items():
        raw = tensor.view(torch.uint8).numpy().tobytes()
        payload[key] = {"dtype": str(tensor.dtype), "shape": list(tensor.shape),
                        "bytes_base64": base64.b64encode(raw).decode("ascii")}
    encoded = json.dumps({"schema": _DIAGNOSTIC_SCHEMA, "mode": mode, "diagnostic": payload},
                         sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    if len(encoded) > _MAX_DIAGNOSTIC_BYTES:
        raise ValueError("diagnostic artifact exceeds size limit")
    with Path(path).open("xb") as stream:
        stream.write(encoded)


def load_diagnostic(path: str | Path, *, expected_sha256: str, expected_mode: str) -> dict:
    """Load one artifact only after matching an independently supplied SHA-256.

    Hashes detect corruption relative to the trusted inventory, not authenticity
    or independent provenance. Reject oversized files, duplicate JSON keys,
    unexpected fields, invalid data and modes before numerical comparison.
    """
    if not isinstance(expected_sha256, str) or len(expected_sha256) != 64 or any(c not in "0123456789abcdef" for c in expected_sha256):
        raise ValueError("expected_sha256 must be lowercase SHA-256")
    if expected_mode not in ("joint", "sequential"):
        raise ValueError("invalid expected mode")
    with Path(path).open("rb") as stream:
        data = stream.read(_MAX_DIAGNOSTIC_BYTES + 1)
    if len(data) > _MAX_DIAGNOSTIC_BYTES or hashlib.sha256(data).hexdigest() != expected_sha256:
        raise ValueError("diagnostic artifact too large or hash mismatch")
    try:
        envelope = json.loads(data, object_pairs_hook=_reject_duplicate_keys,
                              parse_constant=lambda _: (_ for _ in ()).throw(ValueError("nonfinite JSON")))
        if not isinstance(envelope, dict) or set(envelope) != {"schema", "mode", "diagnostic"} or envelope["schema"] != _DIAGNOSTIC_SCHEMA or envelope["mode"] != expected_mode:
            raise ValueError("unexpected diagnostic envelope or mode")
        record = envelope["diagnostic"]
        if not isinstance(record, dict):
            raise ValueError("diagnostic must be a mapping")
        for key in ("initial_latent", "image", "gradient"):
            item = record[key]
            if not isinstance(item, dict) or set(item) != {"dtype", "shape", "bytes_base64"} or item["dtype"] not in _FLOAT_DTYPES:
                raise ValueError(f"invalid {key} descriptor")
            shape = item["shape"]
            if not isinstance(shape, list) or not shape or len(shape) > 8 or any(type(n) is not int or n <= 0 for n in shape):
                raise ValueError(f"invalid {key} shape")
            raw = base64.b64decode(item["bytes_base64"], validate=True)
            dtype = _FLOAT_DTYPES[item["dtype"]]
            if math.prod(shape) * torch.empty((), dtype=dtype).element_size() != len(raw):
                raise ValueError(f"invalid {key} byte count")
            record[key] = torch.frombuffer(bytearray(raw), dtype=dtype).reshape(shape).clone()
        _validate_diagnostic(record, expected_mode)
        return record
    except (KeyError, TypeError, ValueError, UnicodeError, RecursionError, binascii.Error, OverflowError) as exc:
        raise ValueError("invalid diagnostic artifact") from exc


@dataclass(frozen=True)
class PilotProvenance:
    """Explicitly non-secret metadata supplied by the operator, not verified claims."""
    prompt: str
    seed: int
    mode: str
    device_description: str
    physical_vram_bytes: int
    software_versions: dict[str, str]
    model_revisions: dict[str, str]
    model_file_sha256: dict[str, str]
    scheduler_config: dict
    verification_status: str = "unverified"


def save_result(output: str | Path, result: TeacherResult, provenance: PilotProvenance) -> None:
    """Write non-overwriting local artifacts. Do not pass secrets in metadata.

    This is an audit export, not a resumable optimizer checkpoint. The user must
    inspect metadata for secrets; no environment or credentials are captured.
    """
    if provenance.verification_status != "unverified":
        raise ValueError("verification status cannot be asserted by this exporter")
    if provenance.mode not in {"joint", "sequential"}:
        raise ValueError("unknown mode")
    if not provenance.prompt.strip() or provenance.physical_vram_bytes <= 0:
        raise ValueError("prompt and physical VRAM are required")
    if not provenance.model_file_sha256 or not provenance.software_versions or not provenance.scheduler_config:
        raise ValueError("model hashes, software versions and scheduler config are required")
    if any(not isinstance(v, str) or len(v) != 64 or any(c not in "0123456789abcdef" for c in v) for v in provenance.model_file_sha256.values()):
        raise ValueError("model file hashes must be lowercase SHA-256")
    if provenance.model_revisions.get("sd_turbo") != SD_TURBO_REVISION:
        raise ValueError("SD-Turbo revision must match the planned revision")
    if result.updates != 49 or len(result.trace) != 50 or not 0 <= result.best_index < 50:
        raise ValueError("incomplete trajectory cannot be exported as a teacher result")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    tensors = output / "tensors.pt"
    torch.save({"initial_latent": result.initial_latent, "best_latent": result.best_latent,
                "final_latent": result.final_latent, "initial_image": result.initial_image,
                "best_image": result.best_image}, tensors)
    record = {"label": "unverified experimental teacher; not real-equivalence evidence",
              "upstream_commit_expected": RENO_COMMIT, "weights": dict(REWARD_WEIGHTS),
              "selection": "minimum weighted reward loss, excluding regularizer; first tie",
              "scoring_points": 50, "updates": result.updates, "best_index": result.best_index,
              "provenance_operator_supplied": asdict(provenance), "trace": result.trace,
              "tensors_sha256": sha256_file(tensors)}
    (output / "manifest.json").write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
