#!/usr/bin/env python3
"""Copy landed full-ReNO teacher PNGs for the 15 gate prompts.

Reads timing.json beside an existing image.png. Does not load SD-Turbo, does
not decode latents, and does not push a kernel. A copied PNG is the teacher
render already on disk. It is not an Equal-cat score and not a Phase A pass.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks" / "kaggle_short_reno_gate"
sys.path.insert(0, str(NOTEBOOK))

from short_reno_gate_entry import GATE_PROMPTS, REQUIRED_NOUN_IDS  # noqa: E402

OUT = ROOT / "artifacts" / "gate_teacher_upper_bound_2026-12-01"
SKIP = {".venv-tto", ".venv", "site-packages", ".git", "node_modules"}
TEACHER_WEIGHTS = {"HPS": 5.0, "ImageReward": 1.0, "CLIP": 1.0, "PickScore": 0.05}
GATE_BY_ID = {row["prompt_id"]: row for row in GATE_PROMPTS}


def _skipped(path: Path) -> bool:
    return any(part in SKIP for part in path.parts)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _trace_summary(record_path: Path) -> dict | None:
    if not record_path.is_file():
        return None
    teacher = json.loads(record_path.read_text())["payload"]["teacher"]
    trace = teacher["trace"]
    best = int(teacher["best_index"])
    identity = trace[0]
    chosen = trace[best]
    return {
        "best_index": best,
        "updates": int(teacher["updates"]),
        "n_points": len(trace),
        "identity_weighted_reward_loss": float(identity["weighted_reward_loss"]),
        "best_weighted_reward_loss": float(chosen["weighted_reward_loss"]),
        "identity_losses": {name: float(value) for name, value in identity["losses"].items()},
        "best_losses": {name: float(value) for name, value in chosen["losses"].items()},
    }


def find_gate_pairs(root: Path) -> tuple[list[dict], int]:
    """One row per pair folder whose prompt_id is one of the 15 gate prompts."""
    found = []
    scanned = 0
    for timing_path in root.rglob("timing.json"):
        if _skipped(timing_path) or "pairs" not in timing_path.parts:
            continue
        scanned += 1
        meta = json.loads(timing_path.read_text())
        pair = meta.get("pair") or {}
        prompt_id = pair.get("prompt_id")
        if prompt_id not in GATE_BY_ID:
            continue
        folder = timing_path.parent
        image = folder / "image.png"
        weights = meta.get("reward_weights") or {}
        official = GATE_BY_ID[prompt_id]
        found.append({
            "prompt_id": prompt_id,
            "category": official["category"],
            "text": official["text"],
            "seed": str(pair.get("seed")),
            "split": pair.get("split"),
            "prompt_on_disk": pair.get("prompt"),
            "text_matches_gate": pair.get("prompt") == official["text"],
            "noun_gate": prompt_id in REQUIRED_NOUN_IDS,
            "folder": str(folder),
            "image_present": image.is_file(),
            "synthetic": meta.get("synthetic"),
            "mode": meta.get("mode"),
            "kind": meta.get("kind"),
            "device": meta.get("device"),
            "reward_weights": weights,
            "weights_match_teacher": {name: float(weights[name]) for name in TEACHER_WEIGHTS if name in weights} == TEACHER_WEIGHTS,
            "image_sha256_claimed": (meta.get("artifacts_sha256") or {}).get("image"),
            "gpu_name": (meta.get("runtime") or {}).get("gpu_name"),
        })
    return found, scanned


def choose_copies(rows: list[dict]) -> list[dict]:
    """Keep one folder per (prompt_id, seed). Prefer a real PNG, then a shorter path."""
    grouped: dict[tuple[str, str], list[dict]] = {}
    for row in rows:
        grouped.setdefault((row["prompt_id"], row["seed"]), []).append(row)
    chosen = []
    for key in sorted(grouped):
        group = grouped[key]
        group.sort(key=lambda row: (not row["image_present"], len(row["folder"]), row["folder"]))
        keep = dict(group[0])
        keep["n_copies_on_disk"] = len(group)
        keep["copy_folders"] = [row["folder"] for row in group]
        chosen.append(keep)
    return chosen


def export_pairs(root: Path, out: Path) -> dict:
    rows, scanned = find_gate_pairs(root)
    chosen = choose_copies(rows)
    out.mkdir(parents=True, exist_ok=True)
    exported = []
    for row in chosen:
        item = dict(row)
        item.pop("copy_folders")
        item["copy_folders"] = row["copy_folders"]
        if row["image_present"]:
            source = Path(row["folder"]) / "image.png"
            digest = _sha256(source)
            name = f"{row['prompt_id'].replace(':', '_')}__{row['seed']}.png"
            dest = out / name
            if not dest.is_file() or _sha256(dest) != digest:
                shutil.copy2(source, dest)
            item["export_png"] = name
            item["image_sha256"] = digest
            item["image_sha256_matches_timing"] = digest == row["image_sha256_claimed"]
            item["trace"] = _trace_summary(source.parent / "record.json")
        else:
            item["export_png"] = None
            item["image_sha256"] = None
            item["image_sha256_matches_timing"] = False
            item["trace"] = None
        exported.append(item)
    present = sorted({row["prompt_id"] for row in exported if row["export_png"]})
    missing = [row["prompt_id"] for row in GATE_PROMPTS if row["prompt_id"] not in present]
    payload = {
        "schema": "gate-teacher-upper-bound-v1",
        "ts": datetime.now(timezone.utc).isoformat(),
        "root": str(root),
        "timing_files_in_pairs": scanned,
        "sd_turbo_loaded": False,
        "decoded_latents": False,
        "equal_cat_scored": False,
        "clears_random_0_6135": False,
        "visual_pass": None,
        "reward_delta_is_not_a_pass": True,
        "teacher_protocol": "joint mode, 50 points / 49 updates, weights HPS 5, ImageReward 1, CLIP 1, PickScore 0.05",
        "gate_prompt_ids": [row["prompt_id"] for row in GATE_PROMPTS],
        "present_prompt_ids": present,
        "missing_prompt_ids": missing,
        "noun_gate_prompt_ids": list(REQUIRED_NOUN_IDS),
        "noun_gate_present": [prompt_id for prompt_id in REQUIRED_NOUN_IDS if prompt_id in present],
        "n_unique_pairs": len(exported),
        "n_exported_pngs": sum(1 for row in exported if row["export_png"]),
        "pairs": exported,
    }
    (out / "inventory.json").write_text(json.dumps(payload, indent=2) + "\n")
    return payload


def main() -> None:
    payload = export_pairs(ROOT, OUT)
    print(json.dumps({
        "present_prompt_ids": payload["present_prompt_ids"],
        "missing_prompt_ids": payload["missing_prompt_ids"],
        "noun_gate_present": payload["noun_gate_present"],
        "n_exported_pngs": payload["n_exported_pngs"],
        "equal_cat_scored": payload["equal_cat_scored"],
        "clears_random_0_6135": payload["clears_random_0_6135"],
    }, indent=2))


if __name__ == "__main__":
    main()
