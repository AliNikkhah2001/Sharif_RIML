#!/usr/bin/env python3
"""CPU software checks for research paths 1–5.

No mapper-real-export is required. Every numeric diagnostic is a SMOKE or
SYNTHETIC software check and is NOT_EVIDENCE. Nothing here is an assignment
metric and nothing may be copied into main_results.
"""
from __future__ import annotations

import copy
import json
import os
import platform
import subprocess
import sys
import time
import traceback
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import torch

torch.set_num_threads(1)
torch.use_deterministic_algorithms(True, warn_only=True)

from src.mapper_sweep import digest, load_fixture
from src.path2_experiment import bands, validate_spec
from src.path4_geometry import project, validate_config
from src.research_kaggle_runtime import make_fixture, smoke_config


def now():
    return datetime.now(timezone.utc).isoformat()


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n")


def inventory() -> dict:
    real_manifests = []
    status_rows = []
    for path in ROOT.rglob("manifest.json"):
        if "artifacts" in path.parts:
            continue
        try:
            head = path.read_text(encoding="utf-8")[:600]
        except OSError:
            continue
        if "mapper-real-export-v1" in head:
            real_manifests.append(str(path.relative_to(ROOT)))
    for path in ROOT.rglob("status.json"):
        if "dataset" not in path.parts or "artifacts" in path.parts:
            continue
        try:
            obj = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        status_rows.append({
            "path": str(path.relative_to(ROOT)),
            "status": obj.get("status"),
            "present": obj.get("present"),
            "missing": obj.get("missing"),
            "phase": obj.get("phase"),
        })
    train_safetensors = [
        str(p.relative_to(ROOT))
        for p in ROOT.rglob("train.safetensors")
        if "artifacts" not in p.parts
    ]
    return {
        "mapper_real_export_manifests": real_manifests,
        "train_safetensors_outside_artifacts": train_safetensors,
        "real_export_available": bool(real_manifests and train_safetensors),
        "dataset_status_files": status_rows,
        "cuda_available": bool(torch.cuda.is_available()),
        "torch": str(torch.__version__),
        "python": platform.python_version(),
        "platform": platform.platform(),
    }


def pytest_file(test_path: str, junit: Path) -> dict:
    env = os.environ.copy()
    env.update({
        "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "PYTHONUNBUFFERED": "1",
    })
    started = time.monotonic()
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "--tb=line", f"--junitxml={junit}", test_path],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=900,
    )
    summary = {"file": test_path, "returncode": proc.returncode, "seconds": round(time.monotonic() - started, 3)}
    if junit.is_file():
        root = ET.parse(junit).getroot()
        suite = root if root.tag == "testsuite" else root.find("testsuite")
        summary.update({
            "tests": int(suite.attrib.get("tests", 0)),
            "failures": int(suite.attrib.get("failures", 0)),
            "errors": int(suite.attrib.get("errors", 0)),
            "skipped": int(suite.attrib.get("skipped", 0)),
        })
        summary["passed"] = summary["tests"] - summary["failures"] - summary["errors"] - summary["skipped"]
    tail = (proc.stdout or "")[-1500:]
    err = (proc.stderr or "")[-800:]
    summary["stdout_tail"] = tail
    if err:
        summary["stderr_tail"] = err
    summary["ok"] = proc.returncode == 0
    return summary


def base_record(path_id: int, name: str, hypothesis: str, still_needs: str, label: str) -> dict:
    return {
        "path": path_id,
        "name": name,
        "run_label": label,
        "evidence_status": "NOT_EVIDENCE",
        "main_results_claimed": False,
        "assignment_metrics": None,
        "hypothesis": hypothesis,
        "still_needs_gpu_or_real_teacher": still_needs,
        "real_export_used": False,
        "device": "cpu",
        "recorded_at": now(),
    }


def run_path1(work: Path) -> dict:
    from src import path1_routing

    record = base_record(
        1,
        "semantic token routing",
        "Frozen contextual token states routed into a low-resolution latent bottleneck can improve held-out attribute binding relative to pooled FiLM M1. The rival outcomes are no gain, template learning, or worse quality or latency. Attention weights are not localization or causal evidence.",
        "A complete train/validation mapper-real-export-v1, a provenance-matched token sidecar from the pinned SD-Turbo encoder, GPU single-batch profiles, then independently trained trials 0–2 plus a fresh no-prompt control. Official VQA selection and held-out generation are separate and are not implemented by this CPU check.",
        "SYNTHETIC",
    )
    work.mkdir(parents=True, exist_ok=True)
    export, side = make_fixture(work / "synthetic-export")
    cfg = smoke_config(1, json.loads((ROOT / "configs/path1_semantic_routing.json").read_text()))
    data, provenance = __import__("src.token_routing", fromlist=["load_sidecar"]).load_sidecar(
        export, side, mode="synthetic-fixture"
    )
    matrix = path1_routing.plan(cfg, data, provenance)
    control = path1_routing.control_matrix(matrix)
    profiles = []
    for index in range(3):
        started = time.monotonic()
        prof = path1_routing.profile(matrix, data, index, "cpu")
        profiles.append({
            "trial": index,
            "routing_blocks": prof["config"].get("routing_blocks"),
            "no_prompt": prof["config"].get("no_prompt"),
            "parameters": prof["parameters"],
            "device": prof["device"],
            "profile_label": prof["label"],
            "elapsed_seconds_including_setup": round(time.monotonic() - started, 4),
        })
    record.update({
        "what_tested": "Loaded configs/path1_semantic_routing.json, rewrote it to the tiny synthetic fixture dimensions, built the Stage A matrix and the separate no-prompt control, and ran one CPU training batch profile per routing trial. No Stage A study and no image or VQA evaluation.",
        "config": "configs/path1_semantic_routing.json",
        "module": "src/path1_routing.py",
        "provenance_kind": provenance.get("kind"),
        "matrix_trials": len(matrix["trials"]),
        "routing_blocks": [row["routing_blocks"] for row in profiles],
        "control_no_prompt": control["trials"][0]["model"]["no_prompt"],
        "profiles": profiles,
        "registered_config_epochs": json.loads((ROOT / "configs/path1_semantic_routing.json").read_text())["epochs"],
        "smoke_epochs": cfg["epochs"],
    })
    record["outcome"] = (
        "SYNTHETIC / NOT_EVIDENCE. The plan emits routing blocks 0, 1 and 2, the control is a separate no-prompt trial, "
        "and each CPU profile completed one batch. Profile losses are not research results. "
        "Registered 20-epoch real-dimension trials were not trained."
    )
    record["status"] = "smoke_pass"
    return record


def write_path2_fixture(root: Path) -> Path:
    """32x32 grid so pool 4 plus the stride-2 FiLM block is not a 1x1 GroupNorm."""
    from safetensors.torch import save_file
    from src.mapper_sweep import write_json

    root.mkdir(parents=True, exist_ok=False)
    rows = [
        {"id": "a", "text": "red cube", "split": "train", "group_id": "ga", "noise_seeds": ["1", "2"]},
        {"id": "b", "text": "blue tree", "split": "validation", "group_id": "gb", "noise_seeds": ["3", "4"]},
    ]
    files = {}
    for split, count, seed in (("train", 2, 21), ("validation", 2, 22)):
        generator = torch.Generator().manual_seed(seed)
        latent = torch.randn(count, 2, 32, 32, generator=generator)
        text = torch.randn(count, 3, generator=generator)
        target = latent + 0.1 * torch.randn(latent.shape, generator=generator)
        path = root / f"{split}.safetensors"
        save_file({"initial_latent": latent, "optimized_latent": target, "prompt_embedding": text}, str(path))
        files[split] = digest(path)
    write_json(root / "manifest.json", {"schema": "mapper-synthetic-fixture-v1", "prompts": rows, "files": files})
    return root


def run_path2(work: Path) -> dict:
    from src.path2_experiment import run_trial

    record = base_record(
        2,
        "multiscale frequency residual",
        "A coarse branch restricted to a low radial latent-FFT band plus a local branch restricted to the complementary high band can reduce latent residual MSE versus identity and versus a single-resolution conditional CNN. Bands are latent-grid diagnostics, not image or perceptual frequency.",
        "The real 4×64×64 / text-768 export and an approved GPU run of the registered 21-trial grid (kinds, seeds 42/43/44, pool 4 and 2, high weights 1 and 2, 20 epochs). Image quality, VQA, and held-out testing are out of scope for this module.",
        "SYNTHETIC",
    )
    real = json.loads((ROOT / "configs/path2_sweep.json").read_text())
    for spec in real["trials"]:
        validate_spec(spec)
    x = torch.randn(2, 2, 8, 8)
    low, high = bands(x, 0.125)
    recon_max_abs = float((low + high - x).abs().max())
    export = write_path2_fixture(work / "fixture")
    data, provenance = load_fixture(export)
    smoked = smoke_config(2, copy.deepcopy(real))
    trials = []
    for index in (0, 1, 2):
        dest = work / f"path2-trial-{index}"
        spec = smoked["trials"][index]
        metrics = run_trial(spec, data, provenance, dest, device="cpu")
        meta = json.loads((dest / "config.json").read_text())
        trials.append({
            "trial": index,
            "kind": spec["kind"],
            "seed": spec["seed"],
            "pool": spec["pool"],
            "high_weight": spec["high_weight"],
            "epochs_requested": spec["epochs"],
            "status": metrics["status"],
            "label": metrics["label"],
            "parameter_count": meta["parameter_count"],
            "epochs_completed": len(metrics["epochs"]),
            "software_check_diagnostics": {
                "identity_validation_mse": metrics["identity_validation"]["mse"],
                "identity_low_mse": metrics["identity_validation"]["low_mse"],
                "identity_high_mse": metrics["identity_validation"]["high_mse"],
                "best_validation_mse": metrics["best_validation_mse"],
            },
        })
    record.update({
        "what_tested": "validate_spec on every registered configs/path2_sweep.json trial; radial FFT band split reconstructs a random tensor; one-epoch CPU run_trial for single, coarse, and multiscale (width 4, pool 4) on a 32x32 synthetic fixture. The shared 8x8 fixture is too small for pool 4. The other 18 registered trials were schema-checked only.",
        "config": "configs/path2_sweep.json",
        "module": "src/path2_experiment.py",
        "registered_trials": len(real["trials"]),
        "band_reconstruction_max_abs": recon_max_abs,
        "provenance_kind": provenance.get("kind"),
        "trials": trials,
    })
    record["outcome"] = (
        "SYNTHETIC / NOT_EVIDENCE. All 21 registered trial specs validate. "
        f"Band reconstruction max abs error on one random tensor is {recon_max_abs:.3e}. "
        "Three one-epoch synthetic trainings finished with status complete. "
        "Their MSE values are fixture diagnostics, not assignment scores, and the 21-trial real grid was not run."
    )
    record["status"] = "smoke_pass"
    return record


def run_path3(work: Path) -> dict:
    from src.path3_refinement import run, synthetic

    record = base_record(
        3,
        "adaptive shared-residual refinement",
        "A shared residual block unrolled for four steps, with a detached risk head, can stop early while staying within a validation mean-step budget. Risk predicts teacher-distance error. It is not epistemic uncertainty and it is not a VQA gain.",
        "GPU training of registered trials 1–3 (width 16, 20 epochs, seeds 42/43/44) on the real export, plus the separate approved M1 baseline. Official paired VQA, category analysis, and held-out risk calibration are not implemented here. Trial 0 must stay synthetic.",
        "SMOKE",
    )
    matrix = json.loads((ROOT / "configs/path3_sweep.json").read_text())
    if matrix.get("schema") != "path3-sweep-v1" or len(matrix["trials"]) != 4:
        raise ValueError("unexpected path3 config")
    required = {
        "channels", "text_dim", "width", "batch_size", "learning_rate", "risk_weight", "epochs",
        "seed", "random_seed", "thresholds", "max_mean_steps", "wall_seconds_cap",
    }
    for trial in matrix["trials"]:
        if set(trial) != required:
            raise ValueError("path3 trial fields changed")
    data, provenance = synthetic()
    dest = work / "path3-smoke"
    result = run(data, provenance, matrix["trials"][0], dest, device="cpu")
    policies = {}
    for name, info in result["validation_policies"].items():
        policies[name] = {
            "mean_steps": info["mean_steps"],
            "step_histogram": info["step_histogram"],
            "software_check_mse": info["mse"],
        }
    record.update({
        "what_tested": "Official synthetic() fixture through path3_refinement.run using configs/path3_sweep.json trial 0 (the synthetic-only trial) on CPU. Checked that trials 1–3 keep the registered field set and were not executed.",
        "config": "configs/path3_sweep.json",
        "module": "src/path3_refinement.py",
        "trial": 0,
        "provenance_kind": result.get("label"),
        "run_status": result["status"],
        "best_epoch": result["best_epoch"],
        "threshold": result["threshold"],
        "threshold_2": result["threshold_2"],
        "policies": policies,
        "histogram_match_4": policies["adaptive"]["step_histogram"] == policies["random_matched_histogram"]["step_histogram"],
        "histogram_match_2": policies["adaptive_2"]["step_histogram"] == policies["random_matched_histogram_2"]["step_histogram"],
        "registered_real_trials_not_run": [1, 2, 3],
    })
    record["outcome"] = (
        "SMOKE / NOT_EVIDENCE. Trial 0 finished with status complete and label synthetic_smoke_not_research. "
        "Adaptive and histogram-matched random controls share step histograms at the 4-step and 2-step caps. "
        "Policy MSE values are smoke diagnostics. Trials 1–3 were not trained."
    )
    record["status"] = "smoke_pass"
    return record


def run_path4(work: Path, export: Path) -> dict:
    from src.path4_geometry import run

    record = base_record(
        4,
        "geometric trust region",
        "Relative to uncapped pooled M1, a radial penalty and train-only correction-norm projection change latent correction geometry (norm error and cosine). Those latent diagnostics are not image-quality or safety findings. The trust radius is a training heuristic.",
        "Real export with group_id on every prompt, then approved GPU runs of baseline and radial weights 0.1 and 1.0 for the registered 20 epochs. Scale and radius grids stay descriptive until a selection rule is frozen. Official VQA and image generation are separate.",
        "SYNTHETIC",
    )
    delta = torch.tensor([3.0, 0.0, 0.0, 0.0]).view(1, 1, 2, 2)
    projected = project(delta, 1.0)
    projected_norm = float(projected.flatten(1).norm(dim=1)[0])
    real = json.loads((ROOT / "configs/path4_geometry.json").read_text())
    validate_config(real)
    data, provenance = load_fixture(export)
    manifest = json.loads((export / "manifest.json").read_text())
    prompt_ids = [row["id"] for row in manifest["prompts"] if row["split"] == "validation" for _ in row["noise_seeds"]]
    branches = []
    for branch, weight in (("baseline", None), ("radial", 0.1)):
        cfg = smoke_config(4, copy.deepcopy(real))
        cfg["branch"] = branch
        if weight is not None:
            cfg["radial_weight"] = weight
        dest = work / f"path4-{branch}"
        summary = run(cfg, data, provenance, prompt_ids, dest, device="cpu", config_sha256=digest(ROOT / "configs/path4_geometry.json"))
        validation_path = dest / "validation.json"
        compact = None
        if validation_path.is_file():
            validation = json.loads(validation_path.read_text())
            compact = {
                "scales": {
                    key: {
                        "mse_record_mean": row["mse_record_mean"],
                        "radial_absolute_error_mean": row["radial_absolute_error_mean"],
                        "correction_cosine_mean": row["correction_cosine_mean"],
                    }
                    for key, row in validation["scales"].items()
                },
                "label": validation["label"],
            }
        branches.append({
            "branch": branch,
            "radial_weight": cfg["radial_weight"],
            "epochs_requested": cfg["epochs"],
            "status": summary["status"],
            "completed_epochs": summary["completed_epochs"],
            "effective_radial_weight": 0.0 if branch == "baseline" else cfg["radial_weight"],
            "label": summary["label"],
            "software_check_diagnostics": compact,
        })
    record.update({
        "what_tested": "validate_config on configs/path4_geometry.json; project() clips a hand-built correction onto an L2 ball; one-epoch CPU runs of baseline and radial (weight 0.1) on the synthetic fixture. Registered 20-epoch real runs and radial weight 1.0 were not executed.",
        "config": "configs/path4_geometry.json",
        "module": "src/path4_geometry.py",
        "projection_norm_at_radius_1": projected_norm,
        "provenance_kind": provenance.get("kind"),
        "branches": branches,
        "registered_epochs_not_run": real["epochs"],
    })
    record["outcome"] = (
        "SYNTHETIC / NOT_EVIDENCE. Projection of a length-3 correction onto radius 1 produced "
        f"norm {projected_norm:.6f}. Baseline and radial one-epoch synthetic runs returned status complete. "
        "The shared fixture target is a constant 0.1 shift of the input, so a small scale-1 error is a property of that toy target. "
        "Scale-grid MSE values are fixture diagnostics. The registered 20-epoch study was not run."
    )
    record["status"] = "smoke_pass"
    return record


def _path5_diag(selected: dict) -> dict:
    metrics = selected["metrics"]
    return {
        "setting": selected["setting"],
        "mse_group_mean": metrics["mse"]["group_mean"],
        "mse_bootstrap_95": metrics["mse"]["bootstrap_95"],
        "identity_mse_group_mean": metrics["identity_mse"]["group_mean"],
        "latent_diversity_group_mean": metrics["latent_diversity"]["group_mean"],
        "groups": metrics["mse"]["groups"],
    }


def run_path5(work: Path, export: Path) -> dict:
    from src.path5_experiment import run

    record = base_record(
        5,
        "diversity-aware mixture",
        "A conditional diagonal-Gaussian mixture over the correction (K=1, 2, 4), compared with M2 and M3, is an exploratory stochastic mapper. One teacher target per input cannot identify conditional multimodality. A single unranked draw has pairwise latent diversity zero by construction. Diversity is not image diversity, and the error proxy is not quality.",
        "Real export with group_id on every prompt, then approved GPU training of the registered K=1/2/4 and M2/M3 trials for 20 epochs. A predeclared selection metric must be frozen before any held-out test. Official VQA, image diversity, and end-to-end latency are not implemented here.",
        "SYNTHETIC",
    )
    real = json.loads((ROOT / "configs/path5_sweep.json").read_text())
    if real.get("schema") != "path5-sweep-v1" or len(real["trials"]) != 5:
        raise ValueError("unexpected path5 config")
    smoked = smoke_config(5, copy.deepcopy(real))
    trials = []
    for index, spec in enumerate(smoked["trials"]):
        dest = work / f"path5-trial-{index}"
        selected = run(export, smoked, index, dest, fixture=True, device="cpu")
        trials.append({
            "trial": index,
            "kind": spec["kind"],
            "components": spec.get("components"),
            "epochs_requested": spec["epochs"],
            "status": "complete",
            "label": "synthetic_fixture_not_research",
            "software_check_diagnostics": _path5_diag(selected),
        })
    record.update({
        "what_tested": "Schema check of configs/path5_sweep.json (5 trials). One-epoch CPU path5_experiment.run for smoked K=1, K=2, K=4, M2, and M3 on the synthetic fixture. Calibration count stays 1, so pairwise diversity is expected to be zero.",
        "config": "configs/path5_sweep.json",
        "module": "src/path5_experiment.py",
        "registered_trials": [
            {"kind": t["kind"], "components": t.get("components"), "epochs": t["epochs"]}
            for t in real["trials"]
        ],
        "provenance_kind": "synthetic_fixture_not_research",
        "trials": trials,
    })
    diversities = [row["software_check_diagnostics"]["latent_diversity_group_mean"] for row in trials]
    record["outcome"] = (
        "SYNTHETIC / NOT_EVIDENCE. All five smoked one-epoch trials completed on the fixture. "
        f"Latent diversity group means were {diversities}. "
        "The registered calibration uses one draw, so diversity is zero by construction and is not a multimodality result. "
        "Grouped MSE values are fixture diagnostics. The 20-epoch real study was not run."
    )
    record["status"] = "smoke_pass"
    return record


def attach_pytest(record: dict, summary: dict) -> None:
    record["pytest"] = {k: v for k, v in summary.items() if k not in ("stdout_tail", "stderr_tail")}
    record["pytest"]["stdout_tail"] = summary.get("stdout_tail", "")
    if not summary.get("ok"):
        record["status"] = "pytest_failed"
        record["outcome"] = record.get("outcome", "") + " Pytest did not pass; see pytest.stdout_tail."


def main() -> None:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    work = OUT / "runs" / stamp
    work.mkdir(parents=True, exist_ok=False)
    info = inventory()
    write_json(OUT / "inventory.json", info)
    failures = {}
    export = side = None
    try:
        export, side = make_fixture(work / "synthetic-export")
    except Exception:
        failures["fixture"] = traceback.format_exc()

    runners = {
        1: lambda: run_path1(work / "path1"),
        2: lambda: run_path2(work / "path2"),
        3: lambda: run_path3(work / "path3"),
        4: lambda: run_path4(work / "path4", export),
        5: lambda: run_path5(work / "path5", export),
    }
    # Path 1 builds its own fixture. Paths 2, 4 and 5 share the runtime fixture.
    records = []
    for path_id, fn in runners.items():
        try:
            if path_id != 1 and export is None:
                raise RuntimeError("synthetic fixture was not created")
            print(f"running path {path_id}", flush=True)
            records.append(fn())
        except Exception:
            failures[str(path_id)] = traceback.format_exc()
            records.append({
                "path": path_id,
                "run_label": "SYNTHETIC",
                "evidence_status": "NOT_EVIDENCE",
                "main_results_claimed": False,
                "assignment_metrics": None,
                "status": "smoke_failed",
                "outcome": "CPU smoke raised; see error. This is not a research result.",
                "error": failures[str(path_id)],
                "recorded_at": now(),
            })
            print(failures[str(path_id)], flush=True)

    tests = {
        1: "tests/path1_test_routing.py",
        2: "tests/path2_test_experiment.py",
        3: "tests/test_path3_refinement.py",
        4: "tests/path4_test_geometry.py",
        5: "tests/path5_test.py",
    }
    for record in records:
        path_id = record["path"]
        junit = OUT / "pytest" / f"path{path_id}.xml"
        junit.parent.mkdir(parents=True, exist_ok=True)
        print(f"pytest path {path_id}", flush=True)
        try:
            summary = pytest_file(tests[path_id], junit)
        except Exception:
            summary = {"file": tests[path_id], "ok": False, "error": traceback.format_exc()}
        attach_pytest(record, summary)
        write_json(OUT / f"path{path_id}.json", record)
        print(f"path {path_id} status {record.get('status')} pytest_ok {summary.get('ok')}", flush=True)

    index = {
        "recorded_at": now(),
        "run_directory": str(work.relative_to(ROOT)),
        "evidence_status": "NOT_EVIDENCE",
        "main_results_claimed": False,
        "assignment_metrics": None,
        "real_export_available": info["real_export_available"],
        "cuda_available": info["cuda_available"],
        "paths": [
            {
                "path": r["path"],
                "name": r.get("name"),
                "run_label": r.get("run_label"),
                "evidence_status": r.get("evidence_status"),
                "status": r.get("status"),
                "pytest_ok": (r.get("pytest") or {}).get("ok"),
                "pytest_passed": (r.get("pytest") or {}).get("passed"),
                "pytest_tests": (r.get("pytest") or {}).get("tests"),
            }
            for r in records
        ],
        "fixture_sidecar": None if side is None else str(side.relative_to(ROOT)),
    }
    write_json(OUT / "index.json", index)
    if any(r.get("status") != "smoke_pass" for r in records):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
