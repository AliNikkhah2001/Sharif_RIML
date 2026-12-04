#!/usr/bin/env python3
"""Kaggle clear-feat win pack (Lane-B).

Joint four-reward ReNO (50 pts) on clear-feat prompts.
Not Equal-cat / not sealed 0.6135.

Hardened 2026-12-04: never require missing kernel-metadata.json;
never soft-fail into a caller retry storm without a real error type.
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

_FULL_GATE_PROMPTS = tuple(gate.GATE_PROMPTS)
_BY_ID = {row["prompt_id"]: row for row in _FULL_GATE_PROMPTS}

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


def _ensure_kernel_metadata() -> Path:
    """Write a minimal kernel-metadata.json if Kaggle did not materialize one."""
    path = HERE / "kernel-metadata.json"
    if path.is_file():
        return path
    meta = {
        "id": os.environ.get("RIML_CLEAR_FEAT_KERNEL_ID", "local/riml-clear-feat-longrun"),
        "title": "riml-clear-feat-longrun-10h-v2",
        "code_file": "clear_feat_longrun.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": False,
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": True,
        "machine_shape": "NvidiaTeslaT4",
        "dataset_sources": [],
        "competition_sources": [],
        "kernel_sources": [],
        "model_sources": [],
        "synthesized": True,
    }
    path.write_text(json.dumps(meta, indent=2) + "\n")
    print("synthesized_kernel_metadata", path, flush=True)
    return path


def _assert_plan_files_clear() -> None:
    if [r["prompt_id"] for r in CLEAR_FEAT_PROMPTS] != list(CLEAR_FEAT_IDS):
        raise ValueError("clear-feat prompt order drifted")
    meta_path = _ensure_kernel_metadata()
    meta = json.loads(meta_path.read_text())
    # Soft checks: do not hard-require dataset_sources equality (resume dataset optional).
    for key, value in {
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": True,
        "machine_shape": "NvidiaTeslaT4",
    }.items():
        if meta.get(key) != value:
            raise ValueError(f"kernel-metadata {key}={meta.get(key)!r} != {value!r}")
    code_file = meta.get("code_file")
    if code_file not in {"clear_feat_wins.ipynb", "clear_feat_longrun.ipynb", None}:
        # tolerate missing code_file on synthesized meta
        if code_file is not None:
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
    return {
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
        "multiseed_k": int(os.environ.get("RIML_GATE_MULTISEED_K", "4")),
        "status": "cuda_ready" if cuda else "cpu_dry_run",
        "cuda": cuda,
        "kernel_id": os.environ.get(
            "RIML_CLEAR_FEAT_KERNEL_ID",
            json.loads(_ensure_kernel_metadata().read_text()).get("id", "reno-clear-feat-wins-v1"),
        ),
        "call": gate.TRAJECTORY_CALL,
        "n_points": gate.N_POINTS,
        "reward_weights": dict(gate.REWARD_WEIGHTS),
        "pushed": False,
        "gpu_path_executed": False,
        "held_out_vqa": False,
        "equal_cat_scored": False,
        "resilience": "metadata_synthesize + caller must enforce failure budget",
    }


def main() -> None:
    os.environ.setdefault("RIML_GATE_MULTISEED_K", "4")
    os.environ.setdefault("RIML_GATE_OUT", "/kaggle/working/clear_feat_wins")
    # Prefer tmp HF cache (durable artifacts stay under RIML_GATE_OUT only).
    os.environ.setdefault("HF_HOME", "/kaggle/tmp/riml-hf-cache")
    os.environ.setdefault("HUGGINGFACE_HUB_CACHE", "/kaggle/tmp/riml-hf-cache/hub")
    os.environ.setdefault("TRANSFORMERS_CACHE", "/kaggle/tmp/riml-hf-cache/hub")

    _ensure_kernel_metadata()

    # IMPORTANT: do NOT call gate.seed_for(original_index) after narrowing
    # GATE_PROMPTS to the 7-row clear-feat list — seed_for checks
    # 0 <= i < len(GATE_PROMPTS) and blows up on tin (full-list index 7).
    # Observed 2026-12-04 baseline_traceback: ValueError prompt index out of range.
    _full_n = len(_FULL_GATE_PROMPTS)

    def _seed_from_full_index(full_index: int) -> int:
        if type(full_index) is not int or not 0 <= full_index < _full_n:
            raise ValueError(f"full prompt index out of range: {full_index}")
        return int(gate.BASE_SEED + 17 * full_index)

    gate._orig_seed_for = _seed_from_full_index
    gate.GATE_PROMPTS = CLEAR_FEAT_PROMPTS
    gate.REQUIRED_NOUN_IDS = ("color_val:136", "shape_val:83", "shape_val:181")
    gate.HERE = HERE

    # Lane-B extra rounds pass RIML_SEED_OFFSET so cfe.main() does not wipe a
    # notebook-level seed_for monkeypatch (observed: offset was set then
    # overwritten here, making every round identical to baseline).
    seed_offset = int(os.environ.get("RIML_SEED_OFFSET", "0") or "0")

    def seed_for_clear(index: int, _offset: int = seed_offset) -> int:
        if type(index) is not int or not 0 <= index < len(CLEAR_FEAT_PROMPTS):
            raise ValueError(f"clear-feat prompt index out of range: {index}")
        row = CLEAR_FEAT_PROMPTS[index]
        return _seed_from_full_index(ORIGINAL_INDEX[row["prompt_id"]]) + _offset

    gate.seed_for = seed_for_clear  # type: ignore[assignment]
    gate.assert_plan_files = _assert_plan_files_clear  # type: ignore[assignment]
    gate.plan_payload = _plan_payload  # type: ignore[assignment]

    def post_hoc_clear(labels_path=None):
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
