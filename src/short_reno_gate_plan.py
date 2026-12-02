#!/usr/bin/env python3
"""CPU plan for a short multi-reward ReNO pass on the 15 gate prompts.

Does not download weights, does not allocate MPS, and does not push a kernel.
The drafted ``reno-short-tto-priority-v1`` kernel is ImageReward-only Adam.
v2 already showed that objective can raise ImageReward while leaving the
missing noun out of the image (no bird, no square tin). This plan is the
binding screen to run when primary GPU remaining is above 0.

Fifty points and 49 updates match the landed joint teacher. Ten points cannot
reach the stoplight teacher's best index 43. Fifteen images are still not the
60-per-category Equal-cat mean, and this plan is not the 0.7427 score.
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "notebooks" / "kaggle_short_tto_priority"))

from reno_teacher import REWARD_WEIGHTS  # noqa: E402
from short_tto_entry import GATE_DIGEST, GATE_PROMPTS, gate_digest  # noqa: E402

OUT = ROOT / "artifacts/short_reno_gate_plan/plan.json"
N_POINTS = 50
RANDOM_EQUAL_CAT = 0.6135
TEACHER_EQUAL_CAT = 0.7427


def build_plan() -> dict:
    if gate_digest() != GATE_DIGEST:
        raise RuntimeError("gate digest drifted")
    weights = {name: weight for name, weight in REWARD_WEIGHTS}
    if list(weights) != ["HPS", "ImageReward", "CLIP", "PickScore"]:
        raise RuntimeError(f"reward order drifted: {list(weights)}")
    return {
        "schema": "short-reno-gate-plan-v1",
        "ts": datetime.now(timezone.utc).isoformat(),
        "pushed": False,
        "gpu_path_executed": False,
        "clears_random_0_6135": False,
        "equal_cat_random": RANDOM_EQUAL_CAT,
        "equal_cat_teacher": TEACHER_EQUAL_CAT,
        "kernel_id_proposed": "alinikkhah2001/reno-short-multireward-gate-v1",
        "notebook_dir": "notebooks/kaggle_short_reno_gate",
        "push_command": (
            "artifacts/kaggle_accounts/kaggle_as.sh primary kernels push "
            "-p notebooks/kaggle_short_reno_gate"
        ),
        "follow_on_stub": "src/equal_cat_blip_vqa_followon.py",
        "union_amortize_is_control_only": True,
        "do_not_push_while_gpu_remaining_is_0": True,
        "last_quota": {
            "account": "primary",
            "gpu_remaining": "0.00h",
            "gpu_used": "32.95h",
            "gpu_total": "30.00h",
            "tpu_remaining": "20.00h",
            "refresh_at": "2026-12-05T00:00:00",
            "poll_command": "artifacts/kaggle_accounts/kaggle_as.sh primary quota",
        },
        "why_not_the_image_reward_kernel": {
            "kernel_id": "alinikkhah2001/reno-short-tto-priority-v1",
            "reward": "ImageReward-only Adam lr 0.05, 10 steps",
            "local_evidence": (
                "short_tto_mps_v2 8/8, mean ImageReward +0.91, holdout amortize -10.1% vs identity. "
                "Visual read: color_val:136 still has no bird; shape_val:83 still has no square tin."
            ),
        },
        "why_not_teacher_mse_mappers": (
            "hypernoise_merged_v3 best val MSE 0.04155 vs identity 0.04175. "
            "Within-prompt teacher residuals are about 0.01 cosine. Promote gate mse<0.03 is false."
        ),
        "why_not_local_binding_optimization_this_turn": (
            "A binding-aware gradient needs SD-Turbo plus at least CLIP. "
            "v3 pid 3931 holds MPS. Laion CLIP ViT-H-14 at data/raw/reno-staging/laion_clip "
            "is 3.7GB on a 16GB unified-memory machine. It was not loaded."
        ),
        "phase_a_binding_screen": {
            "prompts": list(GATE_PROMPTS),
            "n_prompts": 15,
            "seeds_per_prompt": 1,
            "base_seed": 1,
            "call": f"reno_teacher.run_trajectory(..., mode='joint', n_points={N_POINTS})",
            "n_points": N_POINTS,
            "updates": N_POINTS - 1,
            "why_50_points": (
                "color_val:281 landed teacher best index is 43 of 50. "
                "Ten points never score it. Measured warm T4 optimization for "
                "15 prompts is about 0.30-0.33 GPU-hours. Model load is excluded."
            ),
            "rewards": weights,
            "optimizer": {"name": "SGD", "lr": 5, "momentum": 0.9, "nesterov": True},
            "grad_clip": 0.1,
            "grad_clip_source": "src/reno_teacher.py run_trajectory clip_grad_norm_(z, 0.1)",
            "regularizer_weight": 0.01,
            "machine_shape": "NvidiaTeslaT4",
            "pass_rule": (
                "Read the 15 identity-vs-best pairs. Phase A passes only if prompts that "
                "ImageReward left unbound (bird in color_val:136, square tin in shape_val:83, "
                "separate volcano in shape_val:181) gain the missing attribute. "
                "ImageReward delta alone is not a pass."
            ),
        },
        "phase_b_equal_cat": {
            "run_only_if_phase_a_binds": True,
            "grid": "5 prompts x 12 seeds = 60 images in each of color, shape, texture",
            "scorer": "official BLIP-VQA, not template 'and' questions",
            "promote_if": "equal-cat mean > 0.6135, with the scored images visually checked",
            "teacher_reference": TEACHER_EQUAL_CAT,
        },
        "explicitly_not_sufficient": [
            "Union amortize of v2+v3 ImageReward latents (src/amortize_tto_union.py).",
            "Another ImageReward-only short TTO, including v3 and reno-short-tto-priority-v1.",
            "Fifteen single-seed images, even from the four-reward objective.",
        ],
    }


def main() -> None:
    plan = build_plan()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(plan, indent=2) + "\n")
    print(
        json.dumps(
            {
                "wrote": str(OUT),
                "n_points": plan["phase_a_binding_screen"]["n_points"],
                "rewards": plan["phase_a_binding_screen"]["rewards"],
                "pushed": False,
                "clears_random_0_6135": False,
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
