#!/usr/bin/env python3
"""Copy landed teacher PNGs next to a downloaded 50-point gate best.

Runs after the Dec 5 gate download. It does not generate images, does not
load SD-Turbo, and does not change the 15 official prompts. The four prompts
that already have teacher PNGs are context for Read before the noun decision.
A copied pair is not a visual pass and not an Equal-cat score.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks" / "kaggle_short_reno_gate"
sys.path.insert(0, str(NOTEBOOK))

from short_reno_gate_entry import GATE_PROMPTS, REQUIRED_NOUN_IDS, SCORE_SCHEMA  # noqa: E402

TEACHER_DIR = ROOT / "artifacts" / "gate_teacher_upper_bound_2026-12-01"
DEFAULT_OUT = ROOT / "artifacts" / "gate_teacher_vs_short_gate_2026-12-05"
SCHEMA = "gate-teacher-vs-short-gate-v1"
EXPECTED_UPDATES = 49


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n")
    tmp.replace(path)


def _slug(prompt_id: str) -> str:
    return prompt_id.replace(":", "_")


def _official_index() -> dict[str, int]:
    if len(GATE_PROMPTS) != 15:
        raise RuntimeError(f"official gate list must stay 15, got {len(GATE_PROMPTS)}")
    return {row["prompt_id"]: index for index, row in enumerate(GATE_PROMPTS)}


def load_teachers(teacher_dir: Path) -> list[dict]:
    """Rows in the upper-bound inventory that already have a PNG on disk."""
    inventory_path = teacher_dir / "inventory.json"
    if not inventory_path.is_file():
        raise FileNotFoundError(f"missing teacher inventory: {inventory_path}")
    inventory = json.loads(inventory_path.read_text())
    rows = []
    for pair in inventory.get("pairs") or []:
        name = pair.get("export_png")
        if not name:
            continue
        png = teacher_dir / name
        if not png.is_file():
            continue
        claimed = pair.get("image_sha256")
        digest = _sha256(png)
        if claimed and digest != claimed:
            raise ValueError(f"teacher png hash mismatch: {name}")
        trace = pair.get("trace") or {}
        rows.append({
            "prompt_id": pair["prompt_id"],
            "text": pair.get("text"),
            "seed": str(pair.get("seed")),
            "export_png": name,
            "source": str(png),
            "image_sha256": digest,
            "teacher_best_index": trace.get("best_index"),
            "teacher_updates": trace.get("updates"),
            "teacher_n_points": trace.get("n_points"),
        })
    rows.sort(key=lambda row: (row["prompt_id"], row["seed"]))
    return rows


def _refuse_wrong_budget(gate_dir: Path) -> str | None:
    plan_path = gate_dir / "plan.json"
    if not plan_path.is_file():
        return None
    plan = json.loads(plan_path.read_text())
    n_points = plan.get("n_points")
    updates = plan.get("updates")
    if n_points != 50 or updates != 49:
        return f"gate plan is n_points={n_points} updates={updates}, expected 50/49"
    return None


def load_gate_bests(gate_dir: Path) -> dict[str, dict]:
    scores_path = gate_dir / "scores.json"
    if not scores_path.is_file():
        raise FileNotFoundError(f"missing gate scores.json: {scores_path}")
    payload = json.loads(scores_path.read_text())
    if payload.get("schema") != SCORE_SCHEMA:
        raise ValueError(f"gate scores schema is {payload.get('schema')}")
    found: dict[str, dict] = {}
    for row in payload.get("results") or []:
        prompt_id = row.get("prompt_id")
        best_name = row.get("best_png")
        if not prompt_id or not best_name:
            continue
        png = gate_dir / "images" / best_name
        found[prompt_id] = {
            "prompt_id": prompt_id,
            "text": row.get("text"),
            "index": row.get("index"),
            "seed": row.get("seed"),
            "updates": row.get("updates"),
            "best_index": row.get("best_index"),
            "best_png": best_name,
            "source": str(png) if png.is_file() else None,
            "image_present": png.is_file(),
        }
    return found


def export_compare(gate_dir: Path, teacher_dir: Path, out: Path) -> dict:
    """Copy teacher PNGs beside gate bests for prompts that already have a teacher.

    Prompts without a landed teacher are left out. Missing gate bests are
    recorded and not invented. A 10-point plan copies nothing.
    """
    official = _official_index()
    budget_error = _refuse_wrong_budget(gate_dir)
    teachers = load_teachers(teacher_dir)
    by_prompt: dict[str, list[dict]] = {}
    for row in teachers:
        if row["prompt_id"] not in official:
            continue
        by_prompt.setdefault(row["prompt_id"], []).append(row)
    base = {
        "schema": SCHEMA,
        "ts": datetime.now(timezone.utc).isoformat(),
        "gate_dir": str(gate_dir),
        "teacher_dir": str(teacher_dir),
        "out": str(out),
        "sd_turbo_loaded": False,
        "generated": False,
        "prompts_changed": False,
        "official_prompt_count": len(GATE_PROMPTS),
        "visual_pass": None,
        "equal_cat_scored": False,
        "clears_random_0_6135": False,
        "reward_delta_is_not_a_pass": True,
        "noun_gate_prompt_ids": list(REQUIRED_NOUN_IDS),
        "noun_gate_in_compare": [],
        "before_noun_decision": True,
        "note": (
            "Side-by-side copies of landed joint-teacher PNGs and the short-gate "
            "best for the same prompt_id. Read these before the bird, square tin, "
            "and volcano decision. This folder does not skip those three prompts "
            "and it is not a pass."
        ),
    }
    if budget_error:
        payload = {
            **base,
            "status": "refused_not_50_point",
            "reason": budget_error,
            "copied": [],
            "missing_gate_best": sorted(by_prompt),
            "n_copied_prompts": 0,
        }
        return payload
    gate_bests = load_gate_bests(gate_dir)
    copied = []
    missing = []
    for prompt_id in sorted(by_prompt):
        gate = gate_bests.get(prompt_id)
        expected = f"{official[prompt_id]:02d}_best.png"
        if (
            gate is None
            or not gate["image_present"]
            or gate.get("updates") != EXPECTED_UPDATES
        ):
            missing.append({
                "prompt_id": prompt_id,
                "expected_best_png": expected,
                "gate_present": gate is not None and bool(gate.get("image_present")),
                "updates": None if gate is None else gate.get("updates"),
                "reason": "gate_best_missing" if gate is None or not gate.get("image_present") else "updates_not_49",
            })
            continue
        folder = out / _slug(prompt_id)
        folder.mkdir(parents=True, exist_ok=True)
        gate_dest = folder / "gate_best.png"
        shutil.copyfile(gate["source"], gate_dest)
        teacher_copies = []
        for teacher in by_prompt[prompt_id]:
            dest_name = f"teacher__{teacher['seed']}.png"
            dest = folder / dest_name
            shutil.copyfile(teacher["source"], dest)
            teacher_copies.append({
                "seed": teacher["seed"],
                "file": dest_name,
                "image_sha256": _sha256(dest),
                "teacher_best_index": teacher["teacher_best_index"],
                "teacher_n_points": teacher["teacher_n_points"],
                "teacher_updates": teacher["teacher_updates"],
            })
        item = {
            "prompt_id": prompt_id,
            "text": by_prompt[prompt_id][0]["text"],
            "folder": _slug(prompt_id),
            "gate_best_png": "gate_best.png",
            "gate_source_png": gate["best_png"],
            "gate_index": gate["index"],
            "gate_seed": gate["seed"],
            "gate_best_index": gate["best_index"],
            "gate_updates": gate["updates"],
            "gate_best_sha256": _sha256(gate_dest),
            "teachers": teacher_copies,
            "visual_pass": None,
        }
        _write(folder / "pair.json", item)
        copied.append(item)
    payload = {
        **base,
        "status": "copied" if copied and not missing else ("partial" if copied else "gate_best_missing"),
        "copied": copied,
        "missing_gate_best": missing,
        "n_copied_prompts": len(copied),
        "n_teacher_pngs": sum(len(item["teachers"]) for item in copied),
    }
    if copied:
        _write(out / "manifest.json", payload)
    return payload


def waiting_plan(teacher_dir: Path) -> dict:
    """Name the teacher PNGs and the gate filenames they will sit beside.

    Does not create the compare folder and does not invent a gate best.
    """
    official = _official_index()
    teachers = load_teachers(teacher_dir)
    by_prompt: dict[str, list[str]] = {}
    for row in teachers:
        if row["prompt_id"] not in official:
            continue
        by_prompt.setdefault(row["prompt_id"], []).append(row["export_png"])
    return {
        "schema": SCHEMA,
        "status": "waiting_for_gate_download",
        "sd_turbo_loaded": False,
        "generated": False,
        "prompts_changed": False,
        "official_prompt_count": len(GATE_PROMPTS),
        "visual_pass": None,
        "equal_cat_scored": False,
        "clears_random_0_6135": False,
        "noun_gate_prompt_ids": list(REQUIRED_NOUN_IDS),
        "compare_prompt_ids": sorted(by_prompt),
        "expected": [
            {
                "prompt_id": prompt_id,
                "gate_best_png": f"images/{official[prompt_id]:02d}_best.png",
                "teacher_pngs": by_prompt[prompt_id],
            }
            for prompt_id in sorted(by_prompt)
        ],
        "note": "Pass --gate-dir after the 50-point download. Nothing was copied.",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gate-dir", type=Path, default=None, help="downloaded short_reno_gate directory")
    parser.add_argument("--teacher-dir", type=Path, default=TEACHER_DIR)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    if args.gate_dir is None:
        print(json.dumps(waiting_plan(args.teacher_dir), indent=2))
        return 0
    try:
        payload = export_compare(args.gate_dir, args.teacher_dir, args.out)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(json.dumps({
            "schema": SCHEMA,
            "status": "error",
            "error": str(exc),
            "sd_turbo_loaded": False,
            "equal_cat_scored": False,
            "clears_random_0_6135": False,
            "visual_pass": None,
        }, indent=2))
        return 2
    print(json.dumps({
        "status": payload["status"],
        "n_copied_prompts": payload["n_copied_prompts"],
        "missing_gate_best": payload["missing_gate_best"],
        "equal_cat_scored": False,
        "clears_random_0_6135": False,
        "visual_pass": None,
        "out": payload["out"] if payload["status"] in {"copied", "partial"} else None,
    }, indent=2))
    if payload["status"] == "refused_not_50_point":
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
