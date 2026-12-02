#!/usr/bin/env python3
"""Post-noun-gate 180-image joint ReNO path. CPU dry-run does not generate.

Same recipe as notebooks/kaggle_short_reno_gate: joint mode, 50 scoring
points, 49 SGD updates, lr 5, momentum 0.9, Nesterov, grad clip 0.1,
guidance 0, one step, 512, rewards HPS 5 / ImageReward 1 / CLIP 1 /
PickScore 0.05. The 180 rows are the manifest noise seeds, 12 per each of
the 15 gate prompts. Phase A seeds are not in this grid.

CPU (this machine): write plan.json and layout.json, check the BLIP
interchange records, and stop before clone, download, or SD-Turbo.
CUDA on Kaggle runs only when noun_gate_pass.json is present and says the
three-noun read passed. This file does not score BLIP and does not push.

Do not start this while primary GPU remaining is 0.00h. Do not add it to
the gate autopush. A push before the noun read spends the session even
though generation then refuses.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
VENDOR = HERE / "vendor"
GATE_DIR = HERE.parent / "kaggle_short_reno_gate"
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(GATE_DIR))

from equal_cat_blip_vqa_followon import (  # noqa: E402
    GATE_DIGEST,
    N_POINTS,
    PIPE_SEED,
    RANDOM_EQUAL_CAT,
    TEACHER_EQUAL_CAT,
    build_seed_grid,
    gate_digest,
)
from short_reno_gate_entry import (  # noqa: E402
    MODULE_SHA256,
    REWARD_WEIGHTS,
    TEACHER_OPT_SECONDS,
)

METHOD = "reno_joint_50"


def _resolve_kernel_id() -> str:
    env = os.environ.get("RIML_EQUAL_CAT_KERNEL_ID") or os.environ.get("KAGGLE_KERNEL_ID")
    if env:
        return env.strip()
    meta_path = Path(__file__).resolve().parent / "kernel-metadata.json"
    if meta_path.is_file():
        try:
            mid = json.loads(meta_path.read_text()).get("id")
            if isinstance(mid, str) and mid:
                return mid
        except Exception:
            pass
    return "meysamaghili425354/reno-equal-cat-180-v1"


KERNEL_ID = _resolve_kernel_id()
WEEKLY_GPU_HOURS = 30.0
WALL_SECONDS = 9 * 3600
PHASE_A_IMAGES = 15
PASS_SCHEMA = "noun-gate-pass-v1"
REQUIRED_READS = ("color_val:136", "shape_val:83", "shape_val:181")
VENDORED = (
    "reno_teacher.py",
    "sequential_reward_grad.py",
    "requirements-kaggle.txt",
    "short_reno_gate_entry.py",
)
MANIFEST = ROOT / "artifacts/mapper_real_export_v1/manifest.json"
SOURCE_ROOT = ROOT / "data/external/T2I-CompBench"


def output_dir() -> Path:
    kaggle = Path("/kaggle/working")
    if kaggle.is_dir():
        return kaggle / "equal_cat_180"
    return ROOT / "artifacts" / "kaggle_equal_cat_180_dryrun"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    digest.update(path.read_bytes())
    return digest.hexdigest()


def assert_vendored() -> dict[str, str]:
    hashes = {}
    for name in VENDORED:
        source = GATE_DIR / name
        copy = VENDOR / name
        if not source.is_file() or not copy.is_file():
            raise FileNotFoundError(f"missing vendored pair for {name}")
        source_hash = _sha256(source)
        copy_hash = _sha256(copy)
        if source_hash != copy_hash:
            raise RuntimeError(f"vendor/{name} drifted from the gate kernel")
        pinned = MODULE_SHA256.get(name)
        if pinned is not None and source_hash != pinned:
            raise RuntimeError(f"{name} no longer matches the gate pin")
        hashes[name] = source_hash
    if N_POINTS != 50:
        raise RuntimeError(f"follow-on must stay on 50 points, got {N_POINTS}")
    if gate_digest() != GATE_DIGEST:
        raise RuntimeError("gate digest drifted")
    return hashes


def _hours(n_images: int, seconds: float) -> float:
    return round(n_images * float(seconds) / 3600.0, 3)


def budget_block() -> dict:
    """Optimization hours from the 1667 warm joint timings. Model load excluded."""
    keys = ("p50", "p90", "max")
    phase_a = {key: _hours(PHASE_A_IMAGES, TEACHER_OPT_SECONDS[key]) for key in keys}
    follow = {key: _hours(180, TEACHER_OPT_SECONDS[key]) for key in keys}
    both = {key: _hours(PHASE_A_IMAGES + 180, TEACHER_OPT_SECONDS[key]) for key in keys}
    headroom = {key: round(WEEKLY_GPU_HOURS - both[key], 3) for key in keys}
    share = {key: round(100.0 * both[key] / WEEKLY_GPU_HOURS, 1) for key in keys}
    return {
        "source": "1667 warm joint timing.json files under artifacts/kaggle_teacher_downloads",
        "seconds": dict(TEACHER_OPT_SECONDS),
        "excludes_model_load": True,
        "excludes_blip_vqa": True,
        "excludes_texture_resume_kernels": True,
        "weekly_gpu_hours": WEEKLY_GPU_HOURS,
        "weekly_refresh": "2026-12-05T00:00:00",
        "phase_a_15_gpu_hours": phase_a,
        "follow_on_180_gpu_hours": follow,
        "phase_a_plus_180_gpu_hours": both,
        "headroom_hours_after_phase_a_plus_180": headroom,
        "percent_of_weekly_30h": share,
        "session_wall_seconds": WALL_SECONDS,
        "wall_is_a_deadline_not_the_planned_spend": True,
        "note": (
            "Fifteen Phase A prompts are about 0.301–0.335 GPU-hours. "
            "The 180-image grid is about 3.606–4.015 GPU-hours. "
            "Together they are about 3.907–4.349 GPU-hours, 13.0–14.5% of the "
            "30.00h weekly total on the quota card, leaving about 25.651h at the "
            "max pair time. Remaining is 0.00h until the 2026-12-05 refresh. "
            "Texture-resume kernels and BLIP scoring are extra. The 9-hour wall "
            "stops a long session; the process exits when the loop finishes."
        ),
    }


def _group_ids() -> dict[str, str]:
    rows = json.loads(MANIFEST.read_text())["prompts"]
    found = {}
    for row in rows:
        if row.get("split") != "validation":
            continue
        group = row.get("group_id")
        if not isinstance(group, str) or not group:
            continue
        found[row["id"]] = group
    return found


def png_relative(category: str, prompt_id: str, seed: str) -> str:
    safe = prompt_id.replace(":", "_")
    return f"images/{category}/{safe}__{seed}_best.png"


def image_id_for(prompt_id: str, seed: str) -> str:
    blob = f"{prompt_id}\0{seed}\0{METHOD}".encode()
    return hashlib.sha256(blob).hexdigest()


def layout_records() -> list[dict]:
    """ImageEntry fields for prepare_run. question_id follows the adapter sort."""
    from t2i_blip_vqa_adapter import ImageEntry, _validate_entries

    grid = build_seed_grid()
    if grid["n_images"] != 180 or grid["generate_now"] is not False:
        raise RuntimeError("seed grid is not the held 180-row plan")
    if grid["phase_a_seed_overlaps"]:
        raise RuntimeError("a Phase A seed collided with a manifest seed")
    if grid["gate_digest_sha256"] != GATE_DIGEST:
        raise RuntimeError("seed grid digest drifted")
    groups = _group_ids()
    staged: dict[str, list[ImageEntry]] = {name: [] for name in ("color", "shape", "texture")}
    holders: dict[tuple[str, str], dict] = {}
    for row in grid["rows"]:
        if row["n_points"] != 50 or row["mode"] != "joint" or row["pipeline_seed"] != PIPE_SEED:
            raise RuntimeError(f"row recipe drifted for {row['prompt_id']}")
        seed = str(int(row["noise_seed"]))
        if seed != row["noise_seed"]:
            raise RuntimeError(f"non-canonical seed {row['noise_seed']}")
        group = groups.get(row["prompt_id"])
        if group is None:
            raise RuntimeError(f"missing group_id for {row['prompt_id']}")
        relative = png_relative(row["category"], row["prompt_id"], seed)
        # Absolute only so the adapter validator accepts the record. The file
        # is not created here. prepare_run later requires the real PNG.
        fake = Path("/equal-cat-180") / relative
        entry = ImageEntry(
            row["prompt_id"],
            row["text"],
            seed,
            image_id_for(row["prompt_id"], seed),
            str(fake),
            METHOD,
            row["category"],
            group,
        )
        staged[row["category"]].append(entry)
        holders[(row["prompt_id"], seed)] = {
            "category": row["category"],
            "prompt_id": row["prompt_id"],
            "prompt": row["text"],
            "seed": seed,
            "image_id": entry.image_id,
            "relative_png": relative,
            "method": METHOD,
            "group_id": group,
            "n_points": 50,
            "updates": 49,
            "mode": "joint",
            "pipeline_seed": PIPE_SEED,
            "phase_a_seed": row["phase_a_seed"],
            "guidance_scale": 0.0,
            "num_inference_steps": 1,
            "resolution": 512,
            "image_exists": False,
            "blip_scored": False,
        }
    records = []
    for category in ("color", "shape", "texture"):
        ordered = _validate_entries(staged[category], check_source_images=False)
        if len(ordered) != 60:
            raise RuntimeError(f"{category} did not validate to 60 records")
        for question_id, entry in enumerate(ordered):
            row = holders[(entry.prompt_id, entry.seed)]
            row["question_id"] = question_id
            row["prepare_run_filename"] = f"{entry.prompt}_{question_id}.png"
            records.append(row)
    if len(records) != 180 or len({row["image_id"] for row in records}) != 180:
        raise RuntimeError("layout record count drifted")
    return records


def plan_payload(*, cuda: bool) -> dict:
    records = layout_records()
    per_category = {name: sum(1 for row in records if row["category"] == name) for name in ("color", "shape", "texture")}
    return {
        "schema": "equal-cat-180-kaggle-plan-v1",
        "ts": datetime.now(timezone.utc).isoformat(),
        "status": "cuda_ready" if cuda else "cpu_dry_run",
        "cuda": cuda,
        "pushed": False,
        "autopush": False,
        "gpu_path_executed": False,
        "measured_sd_turbo": False,
        "mps_touched": False,
        "ran_vqa": False,
        "equal_cat_scored": False,
        "clears_random_0_6135": False,
        "generate_now": False,
        "equal_cat_random": RANDOM_EQUAL_CAT,
        "equal_cat_teacher": TEACHER_EQUAL_CAT,
        "kernel_id": KERNEL_ID,
        "do_not_push_while_gpu_remaining_is_0": True,
        "do_not_add_to_gate_autopush": True,
        "noun_gate_pass_file": "noun_gate_pass.json",
        "noun_gate_required_before_cuda": True,
        "call": "reno_teacher.run_trajectory(..., mode='joint', n_points=50)",
        "n_points": 50,
        "updates": 49,
        "mode": "joint",
        "rewards": {name: weight for name, weight in REWARD_WEIGHTS},
        "optimizer": {"name": "SGD", "lr": 5, "momentum": 0.9, "nesterov": True},
        "grad_clip": 0.1,
        "regularizer_weight": 0.01,
        "guidance_scale": 0.0,
        "num_inference_steps": 1,
        "resolution": 512,
        "pipeline_seed": PIPE_SEED,
        "gate_digest_sha256": GATE_DIGEST,
        "n_images": 180,
        "per_category": per_category,
        "seeds_per_prompt": 12,
        "n_prompts": 15,
        "method": METHOD,
        "machine_shape": "NvidiaTeslaT4",
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": True,
        "dataset_sources": [],
        "wall_seconds": WALL_SECONDS,
        "budget": budget_block(),
        "latent_init": (
            "CPU float32 torch.randn([1, 4, 64, 64]) with Generator.manual_seed(int(noise_seed)), "
            "then cast to CUDA float16. Pipeline generator seed stays 2718."
        ),
        "output_layout": {
            "generation_root": "equal_cat_180/",
            "best_png": "images/{category}/{prompt_id_with_colon_as_underscore}__{noise_seed}_best.png",
            "identity_png": "the same stem with _identity.png, inspection only, not a BLIP row",
            "latents": "the best stem with .pt",
            "blip_method": METHOD,
            "blip_runs": [
                "color-reno_joint_50",
                "shape-reno_joint_50",
                "texture-reno_joint_50",
            ],
            "prepare_run": (
                "src/t2i_blip_vqa_adapter.py prepare_run, one category, method reno_joint_50. "
                "It copies into samples/<literal prompt>_<question_id>.png. question_id is the "
                "adapter sort (prompt_id, int(seed)), not the manifest seed index."
            ),
            "score_command": ".venv-tto/bin/python src/equal_cat_blip_vqa_followon.py --print-score-command",
            "score_out_dir": "one new absolute prepare_run directory per category",
            "equal_cat": "mean of the color, shape, and texture means; clears only if that mean is above 0.6135",
        },
        "push_command": (
            "artifacts/kaggle_accounts/kaggle_as.sh primary kernels push -p notebooks/kaggle_equal_cat_180"
        ),
        "push_only_after": [
            "primary GPU remaining above 0",
            "Phase A best PNGs read",
            "noun_gate_pass.json present with phase_a_passed true",
            "bird, square tin, and separate volcano all passed",
        ],
        "vendor_sha256": assert_vendored(),
        "records": records,
    }


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n")
    tmp.replace(path)


def write_plan(*, cuda: bool) -> Path:
    meta_path = HERE / "kernel-metadata.json"
    meta = json.loads(meta_path.read_text())
    expected = {
        "id": KERNEL_ID,
        "code_file": "equal_cat_180.ipynb",
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": True,
        "machine_shape": "NvidiaTeslaT4",
        "dataset_sources": [],
        "kernel_sources": [],
    }
    for key, value in expected.items():
        if meta.get(key) != value:
            raise RuntimeError(f"kernel-metadata {key}={meta.get(key)!r}")
    out = output_dir()
    payload = plan_payload(cuda=cuda)
    write_json(out / "plan.json", payload)
    layout = {
        "schema": "equal-cat-180-layout-v1",
        "ts": payload["ts"],
        "n_images": 180,
        "method": METHOD,
        "ran_vqa": False,
        "clears_random_0_6135": False,
        "records": payload["records"],
    }
    write_json(out / "layout.json", layout)
    print(f"wrote {out / 'plan.json'} cuda={cuda}", flush=True)
    return out / "plan.json"


def noun_gate_path() -> Path | None:
    env = os.environ.get("RIML_NOUN_GATE_PASS")
    if env:
        return Path(env)
    local = HERE / "noun_gate_pass.json"
    if local.is_file():
        return local
    return None


def noun_gate_decision(path: Path | None = None) -> dict:
    """Accept only an explicit human-read pass. A reward delta is not a pass."""
    path = noun_gate_path() if path is None else path
    if path is None or not path.is_file():
        return {"allow_cuda": False, "reason": "noun_gate_pass.json absent"}
    try:
        payload = json.loads(path.read_text())
    except json.JSONDecodeError as exc:
        return {"allow_cuda": False, "reason": f"noun gate file is not json: {exc}"}
    reads = payload.get("reads")
    reasons = []
    if payload.get("schema") != PASS_SCHEMA:
        reasons.append("schema")
    if payload.get("phase_a_passed") is not True:
        reasons.append("phase_a_passed")
    if payload.get("equal_cat_scored") is not False or payload.get("clears_random_0_6135") is not False:
        reasons.append("equal_cat_flags")
    if payload.get("reward_delta_is_not_a_pass") is not True:
        reasons.append("reward_delta_flag")
    if not isinstance(reads, dict):
        reasons.append("reads")
    else:
        for prompt_id in REQUIRED_READS:
            text = reads.get(prompt_id)
            if not isinstance(text, str) or not text.strip():
                reasons.append(prompt_id)
    return {
        "allow_cuda": not reasons,
        "reason": "noun_gate_passed" if not reasons else "rejected:" + ",".join(reasons),
        "path": str(path),
    }


def _load_vendored_gate():
    path = VENDOR / "short_reno_gate_entry.py"
    spec = importlib.util.spec_from_file_location("equal_cat_180_gate_runtime", path)
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot load vendored gate runtime")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if module.N_POINTS != 50:
        raise RuntimeError("vendored gate is not the 50-point recipe")
    if Path(module.__file__).resolve().parent != VENDOR.resolve():
        raise RuntimeError("vendored gate loaded from the wrong directory")
    return module


def run_cuda(out: Path) -> None:
    """Generate 180 best PNGs. Refuses without CUDA and without the noun-gate file."""
    import time

    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("run_cuda called without CUDA")
    decision = noun_gate_decision()
    if not decision["allow_cuda"]:
        raise RuntimeError(decision["reason"])
    gate = _load_vendored_gate()
    sys.path.insert(0, str(VENDOR))
    from reno_teacher import REWARD_WEIGHTS as teacher_weights
    from reno_teacher import run_trajectory

    if tuple(teacher_weights) != tuple(REWARD_WEIGHTS):
        raise RuntimeError("vendored reward weights drifted")
    source = Path(run_trajectory.__code__.co_filename).resolve()
    if source != (VENDOR / "reno_teacher.py").resolve():
        raise RuntimeError(f"run_trajectory loaded from {source}")
    records = layout_records()
    work = out.parent
    cache = work / "hf-cache"
    cache.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("HF_HOME", str(cache))
    try:
        gate._run(
            [sys.executable, "-m", "pip", "install", "--quiet", "-r", str(VENDOR / "requirements-kaggle.txt")],
            timeout=900,
            log=out / "pip-requirements.log",
        )
        gate._checkout(work / "memsave_source", gate.MEMSAVE_URL, gate.MEMSAVE_COMMIT, out / "memsave-clone.log")
        gate._run(
            [sys.executable, "-m", "pip", "install", "--quiet", str(work / "memsave_source")],
            timeout=600,
            log=out / "pip-memsave.log",
        )
        gate._stage_bpe(out)
        gate._checkout(work / "reno", gate.RENO_URL, gate.RENO_COMMIT, out / "reno-clone.log")
        generate, preprocess, rewards = gate._load_models(work / "reno", cache)
    except Exception as exc:
        payload = plan_payload(cuda=True)
        payload["status"] = "load_failed"
        payload["error_type"] = type(exc).__name__
        payload["error"] = str(exc)
        payload["gpu_path_executed"] = False
        payload["equal_cat_scored"] = False
        payload["clears_random_0_6135"] = False
        write_json(out / "summary.json", payload)
        raise

    started = time.monotonic()
    finished = []
    failures = []
    for record in records:
        if time.monotonic() - started >= WALL_SECONDS:
            failures.append({"prompt_id": record["prompt_id"], "seed": record["seed"], "error_type": "Deadline"})
            break
        dest = out / record["relative_png"]
        dest.parent.mkdir(parents=True, exist_ok=True)
        partial = dest.with_suffix(".partial.pt")
        seed = int(record["seed"])

        def on_point(snapshot, _partial=partial, _record=record, _seed=seed):
            if time.monotonic() - started >= WALL_SECONDS:
                raise TimeoutError("wall clock after a scored point")
            point = snapshot["row"]
            gate._atomic_torch_save(
                {
                    "partial": True,
                    "prompt_id": _record["prompt_id"],
                    "prompt": _record["prompt"],
                    "seed": _seed,
                    "best_index": snapshot["best_index"],
                    "point_index": point["index"],
                    "losses": point["losses"],
                    "weighted_reward_loss": point["weighted_reward_loss"],
                    "z0": snapshot["initial_latent"],
                    "z_best": snapshot["best_latent"],
                    "z_current": snapshot["current_latent_after_update"],
                },
                _partial,
            )

        try:
            generator = torch.Generator(device="cpu").manual_seed(seed)
            latent = torch.randn((1, 4, 64, 64), generator=generator, dtype=torch.float32).to(
                "cuda", dtype=torch.float16
            )
            result = run_trajectory(
                latent,
                record["prompt"],
                generate,
                preprocess,
                rewards,
                mode="joint",
                n_points=50,
                on_point=on_point,
            )
            if result.updates != 49:
                raise RuntimeError(f"expected 49 updates, got {result.updates}")
            identity = dest.with_name(dest.name.replace("_best.png", "_identity.png"))
            gate._save_png(result.initial_image, identity)
            gate._save_png(result.best_image, dest)
            gate._atomic_torch_save(
                {
                    "partial": False,
                    "z0": result.initial_latent,
                    "z_best": result.best_latent,
                    "z_final": result.final_latent,
                    "prompt_id": record["prompt_id"],
                    "prompt": record["prompt"],
                    "seed": seed,
                    "best_index": result.best_index,
                    "n_points": 50,
                    "updates": result.updates,
                },
                dest.with_suffix(".pt"),
            )
            partial.unlink(missing_ok=True)
            finished.append({**record, "image_exists": True, "best_index": result.best_index})
        except Exception as exc:
            failures.append(
                {
                    "prompt_id": record["prompt_id"],
                    "seed": record["seed"],
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                    "traceback": traceback.format_exc()[-4000:],
                }
            )
            print(f"FAILED {record['prompt_id']} {record['seed']}: {type(exc).__name__}: {exc}", flush=True)
            if isinstance(exc, (TimeoutError, torch.cuda.OutOfMemoryError)):
                break
    status = "cuda_complete" if len(finished) == 180 and not failures else "cuda_partial" if finished else "cuda_failed"
    summary = {
        "schema": "equal-cat-180-summary-v1",
        "status": status,
        "n_ok": len(finished),
        "n_failed": len(failures),
        "gpu_path_executed": True,
        "ran_vqa": False,
        "equal_cat_scored": False,
        "clears_random_0_6135": False,
        "elapsed_seconds": time.monotonic() - started,
        "finished": finished,
        "failures": failures,
    }
    write_json(out / "summary.json", summary)
    if failures:
        write_json(out / "failures.json", {"failures": failures})
    print(json.dumps({k: summary[k] for k in ("status", "n_ok", "n_failed", "equal_cat_scored")}), flush=True)
    if failures:
        raise SystemExit(1)


def stage_blip(image_root: Path, dest_root: Path, source_root: Path) -> dict:
    """Copy existing best PNGs into three prepare_run directories. Does not score."""
    from t2i_blip_vqa_adapter import ImageEntry, prepare_run

    image_root = image_root.resolve()
    dest_root = dest_root.resolve()
    if dest_root.exists():
        raise FileExistsError(dest_root)
    records = layout_records()
    grouped: dict[str, list[ImageEntry]] = {name: [] for name in ("color", "shape", "texture")}
    missing = []
    for record in records:
        path = image_root / record["relative_png"]
        if not path.is_file():
            missing.append(record["relative_png"])
            continue
        grouped[record["category"]].append(
            ImageEntry(
                record["prompt_id"],
                record["prompt"],
                record["seed"],
                record["image_id"],
                str(path),
                METHOD,
                record["category"],
                record["group_id"],
            )
        )
    if missing:
        raise FileNotFoundError(f"{len(missing)} best PNGs missing, first {missing[0]}")
    dest_root.mkdir(parents=True)
    outs = []
    try:
        for category in ("color", "shape", "texture"):
            out = dest_root / f"{category}-{METHOD}"
            prepare_run(grouped[category], out, source_root)
            outs.append(str(out))
    except Exception:
        import shutil

        shutil.rmtree(dest_root)
        raise
    return {
        "schema": "equal-cat-180-stage-v1",
        "ran_vqa": False,
        "clears_random_0_6135": False,
        "n_images": 180,
        "prepare_run_dirs": outs,
        "next": ".venv-tto/bin/python src/equal_cat_blip_vqa_followon.py --print-score-command",
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage-blip", action="store_true", help="stage existing PNGs; do not generate or score")
    parser.add_argument("--images", type=Path, default=None)
    parser.add_argument("--dest", type=Path, default=None)
    parser.add_argument("--source", type=Path, default=SOURCE_ROOT)
    args = parser.parse_args(argv)
    if args.stage_blip:
        if args.images is None or args.dest is None:
            raise SystemExit("--stage-blip needs --images and --dest")
        print(json.dumps(stage_blip(args.images, args.dest, args.source)), flush=True)
        return 0
    # This Mac is running short_tto_mps_v3. Do not import torch here.
    on_kaggle = Path("/kaggle/working").is_dir()
    forced = os.environ.get("RIML_EQUAL_CAT_180_CUDA") == "1"
    cuda = False
    if on_kaggle or forced:
        import torch

        cuda = bool(torch.cuda.is_available())
    path = write_plan(cuda=cuda)
    if not cuda:
        print("cpu_dry_run_stop_before_model_download", flush=True)
        summary = {
            "status": "cpu_dry_run",
            "gpu_path_executed": False,
            "measured_sd_turbo": False,
            "mps_touched": False,
            "torch_imported": "torch" in sys.modules,
            "n_images": 180,
            "n_points": 50,
            "ran_vqa": False,
            "clears_random_0_6135": False,
            "plan": str(path),
        }
        print(json.dumps(summary), flush=True)
        return 0
    decision = noun_gate_decision()
    if not decision["allow_cuda"]:
        refused = {
            "status": "refused_noun_gate",
            "gpu_path_executed": False,
            "ran_vqa": False,
            "clears_random_0_6135": False,
            "reason": decision["reason"],
        }
        write_json(path.parent / "summary.json", refused)
        print(json.dumps(refused), flush=True)
        return 2
    run_cuda(path.parent)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
