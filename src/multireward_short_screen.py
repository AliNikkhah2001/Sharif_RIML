#!/usr/bin/env python3
"""CPU structure check for the joint four-reward short screen.

Aligns with ``alinikkhah2001/reno-short-multireward-gate-v1``: the same
``reno_teacher.run_trajectory`` call, joint mode, 50 points, weights HPS 5 /
ImageReward 1 / CLIP 1 / PickScore 0.05, SGD lr 5, momentum 0.9, Nesterov,
grad clip 0.1.

The trajectory uses manufactured tensors. It does not load SD-Turbo, does not
open MPS or CUDA, and does not score BLIP-VQA. A drop in weighted loss is not
a visual pass and is not an Equal-cat score.

The optional v2 pass runs the existing pixel preflag on ImageReward-only
frames. ``needs_read`` is not a pass.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "notebooks" / "kaggle_short_reno_gate"))

from analyze_reno_gate_scores import preflag_rgb, load_rgb  # noqa: E402
from reno_teacher import REWARD_WEIGHTS, run_trajectory  # noqa: E402
from short_reno_gate_entry import (  # noqa: E402
    N_POINTS,
    REQUIRED_NOUN_IDS,
    SCORE_SCHEMA,
    component_deltas,
)

SCHEMA = "multireward-short-screen-v1"
KERNEL_ID = "alinikkhah2001/reno-short-multireward-gate-v1"
RANDOM_EQUAL_CAT = 0.6135

# Short labels from the 2026-12-01 14:08 Read of these same PNGs.
# They are prior notes, not a new visual pass.
PRIOR_V2_READ = {
    "texture_val:132": "both frames already show a tire on a fluffy rug; best is a small reframe",
    "color_val:281": "best adds one yellow signal; the other lights stay street lamps",
    "shape_val:181": "pyramid plus a snowy peak; no separate volcanic cone",
    "texture_val:15": "best separates a leather wallet from the glass window",
    "shape_val:83": "round cookies and round tins; no square tin",
    "shape_val:91": "tiger and striped cub; not a house kitten",
    "color_val:136": "brown bears and a blue bear; no bird",
    "texture_val:207": "bracelets and a coat already present; best is a tighter crop",
}


def _synthetic_rewards() -> dict:
    """HPS wants -1 and ImageReward wants +1. Weight 5 pulls the joint point away from ImageReward."""

    def hps(image, _prompt):
        return (image + 1).square().mean()

    def image_reward(image, _prompt):
        return (image - 1).square().mean()

    def clip(image, _prompt):
        return (0.05 * image).square().mean()

    def pickscore(image, _prompt):
        return (0.05 * image).square().mean()

    return {
        "HPS": hps,
        "ImageReward": image_reward,
        "CLIP": clip,
        "PickScore": pickscore,
    }


def run_structure_case() -> dict:
    if tuple(REWARD_WEIGHTS) != (("HPS", 5.0), ("ImageReward", 1.0), ("CLIP", 1.0), ("PickScore", 0.05)):
        raise RuntimeError(f"reward weights drifted: {REWARD_WEIGHTS}")
    if N_POINTS != 50:
        raise RuntimeError(f"gate n_points drifted: {N_POINTS}")
    initial = torch.tensor([[0.4, 0.4, 0.4, 0.4]], dtype=torch.float32)
    if initial.device.type != "cpu":
        raise RuntimeError("structure case left CPU")
    result = run_trajectory(
        initial,
        "synthetic joint versus ImageReward",
        lambda image, _prompt: image,
        lambda image: image,
        _synthetic_rewards(),
        mode="joint",
        n_points=N_POINTS,
    )
    if result.final_latent.device.type != "cpu":
        raise RuntimeError("trajectory latent left CPU")
    if result.updates != N_POINTS - 1 or len(result.trace) != N_POINTS:
        raise RuntimeError("trajectory length drifted from the 50-point gate")
    ir_losses = [float(row["losses"]["ImageReward"]) for row in result.trace]
    ir_best = min(range(len(ir_losses)), key=ir_losses.__getitem__)
    identity = result.trace[0]["losses"]
    joint = result.trace[result.best_index]["losses"]
    deltas = component_deltas(identity, joint)
    if result.best_index == ir_best:
        raise RuntimeError("manufactured case did not separate joint best from ImageReward best")
    if deltas["ImageReward"] <= 0 or deltas["HPS"] >= 0:
        raise RuntimeError("expected joint best to worsen ImageReward and improve HPS")
    return {
        "kind": "manufactured_tensors",
        "measured_sd_turbo": False,
        "gpu_path_executed": False,
        "mps_touched": False,
        "call": f"reno_teacher.run_trajectory(..., mode='joint', n_points={N_POINTS})",
        "kernel_id": KERNEL_ID,
        "scores_schema_aligned": SCORE_SCHEMA,
        "rewards": {name: weight for name, weight in REWARD_WEIGHTS},
        "optimizer": {"name": "SGD", "lr": 5, "momentum": 0.9, "nesterov": True, "grad_clip": 0.1},
        "n_points": N_POINTS,
        "updates": result.updates,
        "joint_best_index": result.best_index,
        "imagereward_best_index": ir_best,
        "indices_differ": True,
        "identity_losses": {name: float(identity[name]) for name, _ in REWARD_WEIGHTS},
        "joint_best_losses": {name: float(joint[name]) for name, _ in REWARD_WEIGHTS},
        "component_deltas": deltas,
        "identity_weighted_reward_loss": float(result.trace[0]["weighted_reward_loss"]),
        "joint_best_weighted_reward_loss": float(result.trace[result.best_index]["weighted_reward_loss"]),
        "weighted_loss_drop_is_not_a_pass": True,
        "visual_pass": None,
        "phase_a_passed": None,
        "equal_cat_scored": False,
        "note": (
            "On these tensors the joint best (HPS weight 5) is a worse ImageReward frame "
            "than the ImageReward-only best. An ImageReward lift is not the gate."
        ),
    }


def tpu_blockers(root: Path | None = None) -> dict:
    root = root or ROOT
    meta_path = root / "notebooks/kaggle_short_reno_gate/kernel-metadata.json"
    entry_path = root / "notebooks/kaggle_short_reno_gate/short_reno_gate_entry.py"
    adapter_path = root / "src/reno_upstream_adapter.py"
    meta = json.loads(meta_path.read_text())
    entry = entry_path.read_text()
    adapter = adapter_path.read_text()
    checks = {
        "metadata_tpu_off": meta.get("enable_tpu") is False,
        "metadata_gpu_t4": meta.get("enable_gpu") is True and meta.get("machine_shape") == "NvidiaTeslaT4",
        "loader_pins_cuda": 'device = torch.device("cuda")' in entry,
        "run_cuda_refuses_without_cuda": "if not torch.cuda.is_available():" in entry
        and 'raise RuntimeError("run_cuda called without CUDA")' in entry,
        "latent_moved_to_cuda": '.to("cuda", dtype=torch.float16)' in entry,
        "upstream_adapter_requires_cuda": 'if device.type != "cuda":' in adapter
        and 'raise ValueError("upstream ReNO generator requires CUDA")' in adapter,
    }
    blocked = all(checks.values())
    return {
        "checked": checks,
        "source_intact": blocked,
        "can_run_sd_turbo_gate": False if blocked else None,
        "pushed": False,
        "why": (
            "The gate metadata asks for a Tesla T4 and turns TPU off. The loader, the latent, "
            "and the upstream reward adapter all require CUDA. A TPU hour does not set "
            "torch.cuda.is_available(), so this screen does not start there. No TPU kernel was pushed."
            if blocked
            else "A CUDA or TPU guard drifted. Do not treat TPU hours as a substitute until the source is rechecked."
        ),
    }


def screen_v2(summary_path: Path, image_dir: Path) -> dict:
    summary = json.loads(summary_path.read_text())
    rows = []
    for index, row in enumerate(summary["results"]):
        prompt_id = row["prompt_id"]
        pair = {"prompt_id": prompt_id, "index": index, "text": row["text"]}
        for side in ("identity", "best"):
            path = image_dir / f"{index:02d}_{side}.png"
            if not path.is_file():
                pair[side] = {"auto_flag": "image_absent", "reasons": ["image_absent"], "image": str(path)}
                continue
            flag = preflag_rgb(load_rgb(path), prompt_id)
            pair[side] = {
                "image": str(path),
                "auto_flag": flag["auto_flag"],
                "reasons": flag["reasons"],
                "detail": flag["detail"],
                "visual_pass": None,
            }
        pair["prior_read"] = PRIOR_V2_READ.get(prompt_id)
        pair["required_for_phase_a"] = prompt_id in REQUIRED_NOUN_IDS
        pair["heuristic_is_not_a_visual_pass"] = True
        pair["equal_cat_scored"] = False
        rows.append(pair)
    return {
        "source_summary": str(summary_path),
        "reward": summary.get("reward"),
        "n_rows": len(rows),
        "n_likely_fail_best": sum(row["best"]["auto_flag"] == "likely_fail" for row in rows),
        "n_needs_read_best": sum(row["best"]["auto_flag"] == "needs_read" for row in rows),
        "blip_allowed": False,
        "equal_cat_scored": False,
        "rows": rows,
        "note": "Pixel flags on ImageReward-only v2 frames. They are not the Dec 5 joint-gate PNGs and not a BLIP score.",
    }


def build_report(root: Path | None = None, v2_summary: Path | None = None, v2_images: Path | None = None) -> dict:
    root = root or ROOT
    report = {
        "schema": SCHEMA,
        "ts": datetime.now(timezone.utc).isoformat(),
        "measured_sd_turbo": False,
        "gpu_path_executed": False,
        "mps_touched": False,
        "equal_cat_scored": False,
        "clears_random_0_6135": False,
        "equal_cat_random": RANDOM_EQUAL_CAT,
        "gap_vs_random": None,
        "goal_complete": False,
        "structure": run_structure_case(),
        "tpu": tpu_blockers(root),
    }
    if v2_summary is not None and v2_images is not None:
        report["v2_preflag"] = screen_v2(v2_summary, v2_images)
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "artifacts/multireward_short_screen")
    parser.add_argument("--v2-summary", type=Path, default=ROOT / "artifacts/short_tto_mps_v2/summary.json")
    parser.add_argument("--v2-images", type=Path, default=ROOT / "artifacts/short_tto_mps_v2/images")
    parser.add_argument("--skip-v2", action="store_true")
    args = parser.parse_args(argv)
    report = build_report(
        v2_summary=None if args.skip_v2 else args.v2_summary,
        v2_images=None if args.skip_v2 else args.v2_images,
    )
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / "screen.json"
    path.write_text(json.dumps(report, indent=2) + "\n")
    structure = report["structure"]
    print(
        json.dumps(
            {
                "wrote": str(path),
                "joint_best_index": structure["joint_best_index"],
                "imagereward_best_index": structure["imagereward_best_index"],
                "tpu_can_run_gate": report["tpu"]["can_run_sd_turbo_gate"],
                "equal_cat_scored": False,
                "clears_random_0_6135": False,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
