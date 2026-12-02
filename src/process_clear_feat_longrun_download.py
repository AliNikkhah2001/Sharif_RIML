#!/usr/bin/env python3
"""CPU post-process for Lane-B clear-feat longrun downloads.

Scans a Kaggle output tree, inventories images/scores/checkpoints, writes a
noun-Read worklist for bird/tin/volcano, and optionally runs analyze_reno_gate_scores
when scores.json exists.

Does not claim Equal-cat / 0.6135. Does not invent Read passes.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REQUIRED = ("color_val:136", "shape_val:83", "shape_val:181")
OUT_DEFAULT = ROOT / "artifacts/clear_feat_longrun_postprocess"


def _find(root: Path, name: str) -> list[Path]:
    return sorted(root.rglob(name))


def inventory(download: Path) -> dict:
    images = list(download.rglob("*.png"))
    scores = _find(download, "scores.json")
    status = _find(download, "status.json")
    progress = _find(download, "progress.jsonl")
    report = _find(download, "REPORT.md")
    by_id: dict[str, list[str]] = {pid: [] for pid in REQUIRED}
    for p in images:
        s = str(p)
        for pid in REQUIRED:
            token = pid.replace(":", "_")
            if pid in s or token in s or pid.split(":")[1] in p.name:
                by_id[pid].append(str(p.relative_to(download)))
    return {
        "download": str(download),
        "n_png": len(images),
        "scores_json": [str(p.relative_to(download)) for p in scores],
        "status_json": [str(p.relative_to(download)) for p in status],
        "progress_jsonl": [str(p.relative_to(download)) for p in progress],
        "report_md": [str(p.relative_to(download)) for p in report],
        "required_noun_image_hits": {k: v[:20] for k, v in by_id.items()},
        "required_noun_coverage": {k: bool(v) for k, v in by_id.items()},
    }


def write_read_worklist(inv: dict, out: Path) -> Path:
    rows = []
    for pid in REQUIRED:
        rows.append(
            {
                "prompt_id": pid,
                "must_appear": {
                    "color_val:136": "brown bird + blue bear",
                    "shape_val:83": "square tin (not round-only)",
                    "shape_val:181": "separate conical volcano (aug crater/cone preferred; reject twin pyramids)",
                }[pid],
                "candidate_images": inv["required_noun_image_hits"].get(pid, []),
                "read_pass": None,
                "read_note": "",
                "agent_inspected": False,
            }
        )
    payload = {
        "schema": "clear-feat-longrun-noun-read-worklist-v1",
        "ts": datetime.now(timezone.utc).isoformat(),
        "not_equal_cat_blip": True,
        "clears_random_0_6135": False,
        "human_read_still_required": True,
        "offline_priors": {
            "bird_clear": "PASS (local BLIP-rr)",
            "tin_clear": "PASS candidate",
            "volcano_aug_clarity": "SOFT-PASS",
            "volcano_decomp_n32": "FAIL-CLOSED twin peaks",
            "cricket": "FAIL-CLOSED (out of noun gate)",
        },
        "rows": rows,
        "inventory": inv,
    }
    path = out / "noun_read_worklist.json"
    path.write_text(json.dumps(payload, indent=2) + "\n")
    return path


def maybe_analyze(download: Path, out: Path) -> dict | None:
    scores = _find(download, "scores.json")
    if not scores:
        return {"ran": False, "reason": "no_scores_json"}
    images_dir = download / "images"
    if not images_dir.is_dir():
        # try parent of first png
        pngs = list(download.rglob("*.png"))
        images_dir = pngs[0].parent if pngs else download
    cmd = [
        str(ROOT / ".venv-tto/bin/python"),
        str(ROOT / "src/analyze_reno_gate_scores.py"),
        "--scores",
        str(scores[0]),
        "--images",
        str(images_dir),
        "--out",
        str(out / "gate_noun_preflag"),
    ]
    labels = ROOT / "artifacts/gate_binding_failure_labels_2026-12-01/labels.json"
    if labels.is_file():
        cmd.extend(["--labels", str(labels)])
    p = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True)
    return {
        "ran": True,
        "code": p.returncode,
        "cmd": cmd,
        "stdout_tail": (p.stdout or "")[-500:],
        "stderr_tail": (p.stderr or "")[-500:],
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--download",
        type=Path,
        nargs="+",
        default=[
            ROOT / "artifacts/kaggle_meysamaghili425354_longrun_download",
            ROOT / "artifacts/kaggle_cyrusgreatpowerful_longrun_download",
        ],
    )
    ap.add_argument("--out", type=Path, default=OUT_DEFAULT)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    results = []
    for d in args.download:
        if not d.is_dir():
            results.append({"download": str(d), "missing": True})
            continue
        inv = inventory(d)
        sub = args.out / d.name
        sub.mkdir(parents=True, exist_ok=True)
        worklist = write_read_worklist(inv, sub)
        analysis = maybe_analyze(d, sub)
        summary = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "inventory": inv,
            "worklist": str(worklist),
            "analyze": analysis,
            "not_equal_cat_blip": True,
            "clears_random_0_6135": False,
            "next": [
                "Fill noun_read_worklist.json read_pass via agent/human Read",
                "Only if bird+tin+volcano pass: write notebooks/kaggle_equal_cat_180/noun_gate_pass.json",
                "Then push equal-cat 180 on CUDA",
            ],
        }
        (sub / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        results.append(summary)
        print(json.dumps({"download": str(d), "n_png": inv["n_png"], "coverage": inv["required_noun_coverage"]}, indent=2))
    (args.out / "index.json").write_text(
        json.dumps({"ts": datetime.now(timezone.utc).isoformat(), "results": results}, indent=2) + "\n"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
