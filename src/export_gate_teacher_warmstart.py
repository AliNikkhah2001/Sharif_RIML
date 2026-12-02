#!/usr/bin/env python3
"""Map landed teacher latents for an optional later warm-start.

For each gate prompt that already has initial.npy and teacher.npy in a landed
shard, write the path mapping a future kernel or resume can read. teacher.npy
is the optimized latent (the teacher best latent). initial.npy is the Gaussian
that trajectory started from. The Dec 5 autopush does not read this file. It
still pushes the from-scratch 50-point gate.

This script does not load SD-Turbo, does not decode a latent, and does not
push a kernel. Numpy is used only to check dtype and shape.
"""
from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks" / "kaggle_short_reno_gate"
sys.path.insert(0, str(NOTEBOOK))
sys.path.insert(0, str(ROOT / "src"))

from export_gate_teacher_upper_bound import find_gate_pairs  # noqa: E402
from short_reno_gate_entry import GATE_PROMPTS, N_POINTS, REQUIRED_NOUN_IDS  # noqa: E402

OUT = ROOT / "artifacts" / "gate_teacher_warmstart_2026-12-05"
SCHEMA = "gate-teacher-warmstart-v1"
EXPECTED_SHAPE = (4, 64, 64)
INIT_FILE = "teacher.npy"
RANDN_LINE = 'torch.randn((1, 4, 64, 64), generator=generator, dtype=torch.float32)'


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _rel(path: Path, root: Path) -> str:
    resolved = path.resolve()
    try:
        return resolved.relative_to(root.resolve()).as_posix()
    except ValueError:
        return resolved.as_posix()


def landed_roots(repo: Path) -> list[Path]:
    """Shard trees that can hold teacher pair bundles. Not the whole checkout."""
    found = []
    artifacts = repo / "artifacts"
    if artifacts.is_dir():
        for child in sorted(artifacts.iterdir()):
            if child.is_dir() and ("teacher" in child.name or "expscale" in child.name):
                found.append(child)
    for child in sorted(repo.iterdir()):
        if child.is_dir() and child.name.startswith("teacher-"):
            found.append(child)
    return found


def primary_gate_status(repo: Path) -> dict:
    """The autopush target must still be the from-scratch 50-point entry."""
    entry_path = repo / "notebooks" / "kaggle_short_reno_gate" / "short_reno_gate_entry.py"
    push_path = repo / "src" / "push_reno_gate_when_quota.py"
    entry = entry_path.read_text()
    push = push_path.read_text()
    unchanged = (
        N_POINTS == 50
        and RANDN_LINE in entry
        and "n_points=N_POINTS" in entry
        and "teacher.npy" not in entry
        and "warmstart" not in entry
        and "warm_start" not in entry
        and 'KERNEL_DIR = ROOT / "notebooks/kaggle_short_reno_gate"' in push
        and "teacher.npy" not in push
        and "warmstart" not in push
        and "warm_start" not in push
    )
    return {
        "kernel_path": "notebooks/kaggle_short_reno_gate",
        "kernel_id": "alinikkhah2001/reno-short-multireward-gate-v1",
        "init": "torch.randn",
        "n_points": N_POINTS,
        "updates": N_POINTS - 1,
        "uses_warm_start_mapping": False,
        "unchanged": unchanged,
    }


def _best_index(folder: Path) -> int | None:
    path = folder / "record.json"
    if path.is_symlink() or not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text())
    except json.JSONDecodeError:
        return None
    teacher = (payload.get("payload") or {}).get("teacher") or payload.get("teacher")
    if not isinstance(teacher, dict) or "best_index" not in teacher:
        return None
    return int(teacher["best_index"])


def _inspect_npy(path: Path, claimed: str | None) -> dict:
    if path.is_symlink() or not path.is_file():
        return {"ok": False, "reason": "missing"}
    digest = _sha256(path)
    if not claimed:
        return {"ok": False, "reason": "timing_hash_absent", "sha256": digest}
    if digest != claimed:
        return {"ok": False, "reason": "sha256_mismatch", "sha256": digest, "claimed": claimed}
    arr = np.load(path, allow_pickle=False)
    if arr.dtype != np.float32 or tuple(arr.shape) != EXPECTED_SHAPE:
        return {
            "ok": False,
            "reason": "shape_or_dtype",
            "sha256": digest,
            "shape": list(arr.shape),
            "dtype": str(arr.dtype),
        }
    return {"ok": True, "sha256": digest, "shape": list(EXPECTED_SHAPE), "dtype": "float32"}


def _timing_hashes(folder: Path) -> dict:
    meta = json.loads((folder / "timing.json").read_text())
    hashes = meta.get("artifacts_sha256") or {}
    return {"initial": hashes.get("initial"), "teacher": hashes.get("teacher")}


def _evaluate_copy(row: dict) -> dict:
    folder = Path(row["folder"])
    if row.get("synthetic") is not False or row.get("mode") != "joint" or not row.get("weights_match_teacher"):
        return {"ok": False, "reason": "not_measured_joint_teacher", "folder": row["folder"]}
    if row.get("text_matches_gate") is not True:
        return {"ok": False, "reason": "prompt_text_mismatch", "folder": row["folder"]}
    hashes = _timing_hashes(folder)
    initial = _inspect_npy(folder / "initial.npy", hashes["initial"])
    teacher = _inspect_npy(folder / "teacher.npy", hashes["teacher"])
    if not initial["ok"] or not teacher["ok"]:
        reason = initial.get("reason") if not initial["ok"] else teacher.get("reason")
        return {"ok": False, "reason": reason, "folder": row["folder"]}
    return {
        "ok": True,
        "folder": row["folder"],
        "image_present": bool(row.get("image_present")),
        "initial_sha256": initial["sha256"],
        "teacher_sha256": teacher["sha256"],
        "shape": teacher["shape"],
        "dtype": teacher["dtype"],
        "best_index": _best_index(folder),
    }


def _choose(group: list[dict]) -> tuple[dict | None, list[dict], list[dict]]:
    usable = []
    skipped = []
    for row in group:
        verdict = _evaluate_copy(row)
        if verdict["ok"]:
            usable.append(verdict)
        else:
            skipped.append({"folder": verdict["folder"], "reason": verdict["reason"]})
    usable.sort(key=lambda item: (not item["image_present"], len(item["folder"]), item["folder"]))
    if not usable:
        return None, [], skipped
    return usable[0], usable[1:], skipped


def build_mapping(rows: list[dict], scanned: int, path_root: Path, gate_status: dict) -> dict:
    grouped: dict[tuple[str, str], list[dict]] = {}
    for row in rows:
        grouped.setdefault((row["prompt_id"], row["seed"]), []).append(row)
    by_prompt: dict[str, list[dict]] = {}
    rejected = []
    for key in sorted(grouped):
        group = grouped[key]
        chosen, alternates, skipped = _choose(group)
        if chosen is None:
            rejected.append({
                "prompt_id": key[0],
                "seed": key[1],
                "copies": skipped,
            })
            continue
        folder = Path(chosen["folder"])
        by_prompt.setdefault(key[0], []).append({
            "seed": key[1],
            "folder": _rel(folder, path_root),
            "initial_npy": _rel(folder / "initial.npy", path_root),
            "teacher_npy": _rel(folder / "teacher.npy", path_root),
            "warm_start_init": INIT_FILE,
            "initial_sha256": chosen["initial_sha256"],
            "teacher_sha256": chosen["teacher_sha256"],
            "sha256_matches_timing": True,
            "shape": chosen["shape"],
            "dtype": chosen["dtype"],
            "best_index": chosen["best_index"],
            "image_present": chosen["image_present"],
            "n_copies_on_disk": len(group),
            "alternate_teacher_npy": [_rel(Path(item["folder"]) / "teacher.npy", path_root) for item in alternates],
            "skipped_copies": skipped,
        })
    prompts = []
    for official in GATE_PROMPTS:
        seeds = by_prompt.get(official["prompt_id"])
        if not seeds:
            continue
        prompts.append({
            "prompt_id": official["prompt_id"],
            "category": official["category"],
            "text": official["text"],
            "noun_gate": official["prompt_id"] in REQUIRED_NOUN_IDS,
            "seeds": seeds,
        })
    present = [row["prompt_id"] for row in prompts]
    return {
        "schema": SCHEMA,
        "ts": datetime.now(timezone.utc).isoformat(),
        "timing_files_in_pairs": scanned,
        "sd_turbo_loaded": False,
        "decoded_latents": False,
        "arrays_checked_for_shape": True,
        "equal_cat_scored": False,
        "clears_random_0_6135": False,
        "visual_pass": None,
        "primary_autopush": gate_status,
        "warm_start": {
            "init_file": INIT_FILE,
            "meaning": "optimized_latent, the same tensor as the teacher best_latent",
            "on_disk_shape": list(EXPECTED_SHAPE),
            "dtype": "float32",
            "gate_latent_shape": [1, 4, 64, 64],
            "unsqueeze_leading_one": True,
            "initial_npy_is_the_warm_start": False,
            "initial_npy_meaning": "Gaussian the teacher trajectory started from",
        },
        "present_prompt_ids": present,
        "absent_prompt_ids": [row["prompt_id"] for row in GATE_PROMPTS if row["prompt_id"] not in present],
        "noun_gate_prompt_ids": list(REQUIRED_NOUN_IDS),
        "noun_gate_with_latent": [prompt_id for prompt_id in REQUIRED_NOUN_IDS if prompt_id in present],
        "n_prompts": len(prompts),
        "n_seeds": sum(len(row["seeds"]) for row in prompts),
        "rejected_seeds": rejected,
        "prompts": prompts,
    }


def write_mapping(payload: dict, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    (out / "mapping.json").write_text(json.dumps(payload, indent=2) + "\n")


def main() -> int:
    status = primary_gate_status(ROOT)
    if not status["unchanged"]:
        print(json.dumps({"wrote": False, "reason": "primary_from_scratch_gate_changed"}))
        return 2
    rows: list[dict] = []
    scanned = 0
    for root in landed_roots(ROOT):
        found, count = find_gate_pairs(root)
        rows.extend(found)
        scanned += count
    payload = build_mapping(rows, scanned, ROOT, status)
    write_mapping(payload, OUT)
    print(json.dumps({
        "wrote": str(OUT / "mapping.json"),
        "present_prompt_ids": payload["present_prompt_ids"],
        "n_seeds": payload["n_seeds"],
        "noun_gate_with_latent": payload["noun_gate_with_latent"],
        "primary_unchanged": status["unchanged"],
        "uses_warm_start_mapping": status["uses_warm_start_mapping"],
        "equal_cat_scored": False,
        "clears_random_0_6135": False,
        "sd_turbo_loaded": False,
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
