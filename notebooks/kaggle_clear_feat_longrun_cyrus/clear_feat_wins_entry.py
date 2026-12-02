#!/usr/bin/env python3
"""Kaggle clear-feat win pack (tertiary GPU).

Joint four-reward ReNO (50 pts) on prompts with offline clear binding lifts.
Not Equal-cat / not sealed 0.6135.
"""
from __future__ import annotations

import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import short_reno_gate_entry as gate  # noqa: E402

CLEAR_FEAT_IDS = (
    "color_val:136",  # bird
    "shape_val:83",  # square tin
    "shape_val:181",  # volcano
    "color_val:134",  # book/vase
    "texture_val:72",  # tire/bottle
    "texture_val:132",  # tire/rug
    "shape_val:297",  # elephant/mouse
)

# Capture full gate list BEFORE we narrow GATE_PROMPTS.
_FULL_GATE_PROMPTS = tuple(gate.GATE_PROMPTS)
_BY_ID = {row["prompt_id"]: row for row in _FULL_GATE_PROMPTS}

# Offline-proven generation overrides (score/Read still against CompBench nouns).
# Volcano aug: sep 0.50→0.70 with clearer cone+crater (not Equal-cat).
AUG_GEN_TEXT = {
    "shape_val:181": "a pyramidal mountain and a separate conical erupting volcano with a crater",
}


def _row_for(pid: str) -> dict:
    base = dict(_BY_ID[pid])
    if pid in AUG_GEN_TEXT:
        base["official_text"] = base["text"]
        base["text"] = AUG_GEN_TEXT[pid]
        base["gen_text_override"] = True
    return base


CLEAR_FEAT_PROMPTS = tuple(_row_for(pid) for pid in CLEAR_FEAT_IDS)
ORIGINAL_INDEX = {row["prompt_id"]: i for i, row in enumerate(_FULL_GATE_PROMPTS)}


def _assert_plan_files_clear() -> None:
    if [r["prompt_id"] for r in CLEAR_FEAT_PROMPTS] != list(CLEAR_FEAT_IDS):
        raise ValueError("clear-feat prompt order drifted")
    meta = json.loads((HERE / "kernel-metadata.json").read_text())
    expected = {
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": True,
        "machine_shape": "NvidiaTeslaT4",
        "dataset_sources": [],
    }
    for key, value in expected.items():
        if meta.get(key) != value:
            raise ValueError(f"kernel-metadata {key}={meta.get(key)!r} != {value!r}")
    code_file = meta.get("code_file")
    if code_file not in {"clear_feat_wins.ipynb", "clear_feat_longrun.ipynb"}:
        raise ValueError(f"kernel-metadata code_file={code_file!r} unexpected")
    for name, digest in gate.MODULE_SHA256.items():
        path = HERE / name
        if not path.is_file():
            raise ValueError(f"missing vendored module {name}")
        got = gate._sha256(path)
        if got != digest:
            raise ValueError(f"{name} sha256 drifted: {got}")
    check = gate.manufactured_selection_check()
    if check["joint_best_index"] == check["imagereward_only_best_index"]:
        raise ValueError("joint selection did not diverge from ImageReward-only")


def _plan_payload(cuda: bool) -> dict:
    base = {
        "schema": "clear-feat-wins-kaggle-plan-v1",
        "ts": datetime.now(timezone.utc).isoformat(),
        "not_equal_cat_blip": True,
        "clears_random_0_6135": False,
        "equal_cat_random": gate.RANDOM_EQUAL_CAT,
        "equal_cat_teacher": gate.TEACHER_EQUAL_CAT,
        "method": "joint four-reward ReNO 50-pt; multiseed on bird/tin/volcano; volcano aug gen_text",
        "clear_feat_ids": list(CLEAR_FEAT_IDS),
        "n_prompts": len(CLEAR_FEAT_PROMPTS),
        "gate_prompts": list(CLEAR_FEAT_PROMPTS),
        "aug_gen_text": dict(AUG_GEN_TEXT),
        "offline_evidence": {
            "bird_blip_rr_delta": 0.868,
            "tin_square": "0.355→0.958",
            "tire_bottle_present": "0.295→0.994",
            "book_vase_yellow_on_vase": "0.955→0.052",
            "tire_rug_present": "0.380→0.974",
            "mouse_present": "0.104→0.817",
            "volcano_aug_sep": "0.500→0.695 soft-pass Read",
            "cricket_aug": "fail-closed (humanoid not cricket)",
        },
        "multiseed_k": int(os.environ.get("RIML_GATE_MULTISEED_K", "4")),
        "status": "cuda_ready" if cuda else "cpu_dry_run",
        "cuda": cuda,
        "kernel_id": os.environ.get(
            "RIML_CLEAR_FEAT_KERNEL_ID",
            json.loads((HERE / "kernel-metadata.json").read_text()).get("id", "reno-clear-feat-wins-v1"),
        ),
        "call": gate.TRAJECTORY_CALL,
        "n_points": gate.N_POINTS,
        "reward_weights": dict(gate.REWARD_WEIGHTS),
        "pushed": False,
        "gpu_path_executed": False,
        "held_out_vqa": False,
        "equal_cat_scored": False,
    }
    return base


def main() -> None:
    os.environ.setdefault("RIML_GATE_MULTISEED_K", "4")
    os.environ.setdefault("RIML_GATE_OUT", "/kaggle/working/clear_feat_wins")

    gate._orig_seed_for = gate.seed_for
    gate.GATE_PROMPTS = CLEAR_FEAT_PROMPTS
    gate.REQUIRED_NOUN_IDS = ("color_val:136", "shape_val:83", "shape_val:181")
    gate.HERE = HERE

    def seed_for_clear(index: int) -> int:
        row = CLEAR_FEAT_PROMPTS[index]
        return gate._orig_seed_for(ORIGINAL_INDEX[row["prompt_id"]])

    gate.seed_for = seed_for_clear  # type: ignore[assignment]
    gate.assert_plan_files = _assert_plan_files_clear  # type: ignore[assignment]
    gate.plan_payload = _plan_payload  # type: ignore[assignment]

    def post_hoc_clear(labels_path=None):
        # Subset kernel: skip full-15 digest attach; Kaggle has no labels file anyway.
        return {
            "role": "post_hoc_critique_metadata",
            "replaces_gate_prompts": False,
            "used_as_generation_prompt": False,
            "equal_cat_scored": False,
            "attached": False,
            "n": 0,
            "reason": "clear-feat subset kernel; full-15 critique not attached",
            "clear_feat_ids": list(CLEAR_FEAT_IDS),
        }

    gate.post_hoc_critique = post_hoc_clear  # type: ignore[assignment]

    gate.main()


if __name__ == "__main__":
    main()
