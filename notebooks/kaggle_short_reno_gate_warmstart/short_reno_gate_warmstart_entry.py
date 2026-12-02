#!/usr/bin/env python3
"""Optional Dec-5 fallback: same 50-point joint gate, teacher.npy on four prompts.

This is not the autopush target. src/push_reno_gate_when_quota.py still pushes
notebooks/kaggle_short_reno_gate, which draws torch.randn for every prompt.

Push this directory by hand only after that from-scratch gate is downloaded
and a Read fails on one of the four overlapping prompts (color_val:12,
color_val:281, shape_val:91, texture_val:30). Bird, square tin, and volcano
stay torch.randn. There is no teacher latent for them.

CPU: write plan.json and stop before clone or download. CUDA: the same
reno_teacher.run_trajectory joint call as the from-scratch gate. This file
does not poll Kaggle and does not touch MPS.
"""
from __future__ import annotations

import hashlib
import importlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import traceback
import types
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

import warmstart_init

HERE = Path(__file__).resolve().parent

# Same 15 mapper-validation rows as notebooks/kaggle_short_tto_priority, color
# then shape then texture. Digest is sha256 of the compact {prompt_id, category, text} list.
GATE_PROMPTS = (
    {"prompt_id": "color_val:12", "category": "color", "text": "a red bear and a brown book"},
    {"prompt_id": "color_val:134", "category": "color", "text": "a yellow book and a red vase"},
    {"prompt_id": "color_val:136", "category": "color", "text": "a brown bird and a blue bear"},
    {"prompt_id": "color_val:193", "category": "color", "text": "a yellow leaf and a green butterfly"},
    {"prompt_id": "color_val:281", "category": "color", "text": "Many stoplights flash yellow on a snow covered street."},
    {"prompt_id": "shape_val:181", "category": "shape", "text": "a pyramidal mountain and a conical volcano"},
    {"prompt_id": "shape_val:297", "category": "shape", "text": "The big elephant and the small mouse made an unlikely pair."},
    {"prompt_id": "shape_val:83", "category": "shape", "text": "a round cookie and a square tin"},
    {"prompt_id": "shape_val:91", "category": "shape", "text": "a big tiger and a small kitten"},
    {"prompt_id": "shape_val:96", "category": "shape", "text": "a big elephant and a small cricket"},
    {"prompt_id": "texture_val:132", "category": "texture", "text": "a rubber tire and a fluffy rug"},
    {"prompt_id": "texture_val:15", "category": "texture", "text": "a leather wallet and a glass window"},
    {"prompt_id": "texture_val:207", "category": "texture", "text": "a metallic bracelet and a fabric jacket"},
    {"prompt_id": "texture_val:30", "category": "texture", "text": "a plastic container and a glass jar"},
    {"prompt_id": "texture_val:72", "category": "texture", "text": "a rubber tire and a plastic bottle"},
)
GATE_DIGEST = "1baef4609b6c51f05305304f4d4c1e7453500ac7e3171d510f3ca9d447a4910a"
BINDING_NOUNS = {
    "color_val:136": ["bird"],
    "shape_val:83": ["square tin"],
    "shape_val:181": ["separate volcano"],
}
SCORE_SCHEMA = "short-reno-gate-warmstart-scores-v1"
REQUIRED_NOUN_IDS = ("color_val:136", "shape_val:83", "shape_val:181")
# Two attribute slots per official prompt. The kernel records them and leaves
# visual_pass null. Only the three REQUIRED_NOUN_IDS can pass Phase A, and
# only a later read of the PNGs can set that pass.
ATTRIBUTE_SLOTS = {
    "color_val:12": ("red bear", "brown book"),
    "color_val:134": ("yellow book", "red vase"),
    "color_val:136": ("brown bird", "blue bear"),
    "color_val:193": ("yellow leaf", "green butterfly"),
    "color_val:281": ("yellow stoplights", "snow covered street"),
    "shape_val:181": ("pyramidal mountain", "conical volcano"),
    "shape_val:297": ("big elephant", "small mouse"),
    "shape_val:83": ("round cookie", "square tin"),
    "shape_val:91": ("big tiger", "small kitten"),
    "shape_val:96": ("big elephant", "small cricket"),
    "texture_val:132": ("rubber tire", "fluffy rug"),
    "texture_val:15": ("leather wallet", "glass window"),
    "texture_val:207": ("metallic bracelet", "fabric jacket"),
    "texture_val:30": ("plastic container", "glass jar"),
    "texture_val:72": ("rubber tire", "plastic bottle"),
}
REWARD_WEIGHTS = (("HPS", 5.0), ("ImageReward", 1.0), ("CLIP", 1.0), ("PickScore", 0.05))
# Match the landed joint teacher (50 scoring points / 49 SGD updates). A 10-point
# screen only scores indices 0-9. The color_val:281 teacher that shows signal
# housings selects best index 43. See artifacts/gate_teacher_upper_bound_2026-12-01.
N_POINTS = 50
TRAJECTORY_CALL = f"reno_teacher.run_trajectory(..., mode='joint', n_points={N_POINTS})"
# Warm Tesla T4 joint optimization seconds from 1667 timing.json files under
# artifacts/kaggle_teacher_downloads on 2026-12-01. Model load is not included.
TEACHER_OPT_SECONDS = {"n_pairs": 1667, "p50": 72.127, "p90": 74.281, "max": 80.293}
BASE_SEED = 1
PIPE_SEED = 2718
SD_TURBO_REVISION = "b261bac6fd2cf515557d5d0707481eafa0485ec2"
RENO_COMMIT = "bd6f6acfe369ee9c90e2c97c536113bdc1b6dcdb"
RENO_URL = "https://github.com/ExplainableML/ReNO.git"
MEMSAVE_COMMIT = "154f88c432c3c7db404d1e96aaad421f168b503a"
MEMSAVE_URL = "https://github.com/plutonium-239/memsave_torch.git"
BPE_URL = (
    "https://raw.githubusercontent.com/openai/CLIP/"
    "d50d76daa670286dd6cacf3bcd80b5e4823fc8e1/clip/bpe_simple_vocab_16e6.txt.gz"
)
BPE_SHA256 = "924691ac288e54409236115652ad4aa250f48203de50a9e4722a6ecd48d6804a"
BPE_BYTES = 1356917
MODULE_SHA256 = {
    "reno_teacher.py": "41ea9d7aec57d8b91ebf875afc020a47bc30842cd9ce8950bf6a3ca756252a58",
    "sequential_reward_grad.py": "0292f89e4ac7df3844d8eae720a4798ae9dfa992e5b6420ec4f5b3b28da803c7",
}
WALL_SECONDS = 9 * 3600
RANDOM_EQUAL_CAT = 0.6135
TEACHER_EQUAL_CAT = 0.7427


def gate_digest() -> str:
    blob = json.dumps(
        [{"prompt_id": row["prompt_id"], "category": row["category"], "text": row["text"]} for row in GATE_PROMPTS],
        separators=(",", ":"),
        ensure_ascii=True,
    )
    return hashlib.sha256(blob.encode()).hexdigest()


def seed_for(index: int) -> int:
    """One latent seed per prompt. base_seed 1, then +17 per row, matching the IR kernel schedule."""
    if type(index) is not int or not 0 <= index < len(GATE_PROMPTS):
        raise ValueError("prompt index out of range")
    return BASE_SEED + 17 * index


def seed_list() -> list[dict]:
    return [
        {"index": i, "prompt_id": row["prompt_id"], "seed": seed_for(i), "pipeline_seed": PIPE_SEED}
        for i, row in enumerate(GATE_PROMPTS)
    ]


_PLANNED: dict[str, dict] | None = None


def planned_inits() -> dict[str, dict]:
    """Fifteen z0 decisions. Loads the four bundled teacher.npy files on first call."""
    global _PLANNED
    if _PLANNED is None:
        if warmstart_init.NOUN_RANDN_IDS != REQUIRED_NOUN_IDS:
            raise ValueError("warmstart noun ids drifted from the gate")
        warmstart_init.assert_primary_autopush_untouched(HERE.parents[1])
        table = warmstart_init.build_and_verify(
            prompts=list(GATE_PROMPTS),
            seed_for=seed_for,
            notebook_dir=HERE,
            repo=HERE.parents[1],
        )
        _PLANNED = {row["prompt_id"]: row for row in table}
    return _PLANNED


def cuda_initial_latent(prompt_id: str, seed: int, torch_mod):
    """Batch-1 float16 CUDA latent. Teacher rows unsqueeze (4, 64, 64) to (1, 4, 64, 64)."""
    spec = planned_inits()[prompt_id]
    if spec["schedule_seed"] != seed:
        raise RuntimeError(f"{prompt_id} schedule seed drifted")
    if spec["z0_init"] == "torch.randn":
        generator = torch_mod.Generator(device="cpu").manual_seed(seed)
        latent = torch_mod.randn((1, 4, 64, 64), generator=generator, dtype=torch_mod.float32)
    elif spec["z0_init"] == "teacher.npy":
        array = warmstart_init.load_checked_array(HERE / spec["bundled_file"], spec["teacher_sha256"])
        batched = warmstart_init.batch_teacher_array(array)
        latent = torch_mod.from_numpy(np.ascontiguousarray(batched).copy())
    else:
        raise RuntimeError(f"{prompt_id} unknown z0 init {spec['z0_init']}")
    if tuple(latent.shape) != (1, 4, 64, 64):
        raise RuntimeError(f"{prompt_id} refusing latent shape {tuple(latent.shape)}")
    return latent.to("cuda", dtype=torch_mod.float16), spec


def noun_gate_slot(prompt_id: str) -> dict:
    if prompt_id not in ATTRIBUTE_SLOTS:
        raise KeyError(prompt_id)
    return {
        "required_for_phase_a": prompt_id in BINDING_NOUNS,
        "nouns": list(BINDING_NOUNS.get(prompt_id, [])),
        "attribute_slots": list(ATTRIBUTE_SLOTS[prompt_id]),
        "visual_pass": None,
        "visual_verdict": None,
        "reward_delta_is_not_a_pass": True,
    }


def component_deltas(identity: dict, best: dict) -> dict:
    names = [name for name, _ in REWARD_WEIGHTS]
    missing = [name for name in names if name not in identity or name not in best]
    if missing:
        raise KeyError(f"missing reward losses: {missing}")
    return {name: float(best[name]) - float(identity[name]) for name in names}


def _first_strict_argmin(values: list[float]) -> int:
    """Same rule as reno_teacher: a strict improvement replaces the saved point; ties keep the earlier one."""
    if not values:
        raise ValueError("selection needs at least one scored point")
    best_i = 0
    best_v = float(values[0])
    for i, value in enumerate(values):
        value = float(value)
        if value < best_v:
            best_v = value
            best_i = i
    return best_i


def selection_record(trace: list[dict], best_index: int) -> dict:
    """The saved latent is the argmin of the joint weighted loss, not of ImageReward."""
    if type(best_index) is not int or not 0 <= best_index < len(trace):
        raise ValueError("best_index is outside the trace")
    weighted = [float(row["weighted_reward_loss"]) for row in trace]
    ir = [float(row["losses"]["ImageReward"]) for row in trace]
    joint = _first_strict_argmin(weighted)
    ir_best = _first_strict_argmin(ir)
    if best_index != joint:
        raise ValueError(
            f"best latent index {best_index} is not the joint weighted-loss argmin {joint} "
            f"(ImageReward-only argmin is {ir_best})"
        )
    weights = {name: weight for name, weight in REWARD_WEIGHTS}
    return {
        "objective": "weighted_reward_loss",
        "weights": weights,
        "formula": "HPS*5 + ImageReward*1 + CLIP*1 + PickScore*0.05",
        "regularizer_excluded": True,
        "imagereward_only_is_not_the_selection_key": True,
        "selected_index": best_index,
        "imagereward_only_best_index": ir_best,
        "joint_best_idx": best_index,
        "ir_best_idx": ir_best,
        "differs_from_imagereward_only": best_index != ir_best,
    }


def _load_notebook_teacher():
    """Load this directory's reno_teacher even if another copy is already imported."""
    seq_path = HERE / "sequential_reward_grad.py"
    teacher_path = HERE / "reno_teacher.py"
    seq_spec = importlib.util.spec_from_file_location(
        "_kaggle_short_reno_gate_sequential_reward_grad", seq_path
    )
    if seq_spec is None or seq_spec.loader is None:
        raise RuntimeError(f"cannot load {seq_path}")
    seq_mod = importlib.util.module_from_spec(seq_spec)
    seq_spec.loader.exec_module(seq_mod)
    previous = sys.modules.get("sequential_reward_grad")
    sys.modules["sequential_reward_grad"] = seq_mod
    try:
        spec = importlib.util.spec_from_file_location("_kaggle_short_reno_gate_reno_teacher", teacher_path)
        if spec is None or spec.loader is None:
            raise RuntimeError(f"cannot load {teacher_path}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        if previous is None:
            sys.modules.pop("sequential_reward_grad", None)
        else:
            sys.modules["sequential_reward_grad"] = previous
    source = Path(module.run_trajectory.__code__.co_filename).resolve()
    if source != teacher_path.resolve():
        raise RuntimeError(f"selection check loaded {source}")
    if tuple(module.REWARD_WEIGHTS) != tuple(REWARD_WEIGHTS):
        raise RuntimeError(f"vendored REWARD_WEIGHTS drifted: {module.REWARD_WEIGHTS}")
    return module


def manufactured_selection_check() -> dict:
    """CPU tensors only. Proves joint selection can keep a different latent than ImageReward alone.

    Same rewards as the 2026-12-01 screen: HPS wants -1, ImageReward wants +1, and weight 5
    pulls the saved point off the ImageReward argmin. Not an image and not a BLIP score.
    """
    import torch

    teacher = _load_notebook_teacher()

    def hps(image, _prompt):
        return (image + 1).square().mean()

    def image_reward(image, _prompt):
        return (image - 1).square().mean()

    def clip(image, _prompt):
        return (0.05 * image).square().mean()

    def pickscore(image, _prompt):
        return (0.05 * image).square().mean()

    initial = torch.tensor([[0.4, 0.4, 0.4, 0.4]], dtype=torch.float32)
    if initial.device.type != "cpu":
        raise RuntimeError("selection check left CPU")
    result = teacher.run_trajectory(
        initial,
        "synthetic joint versus ImageReward",
        lambda image, _prompt: image,
        lambda image: image,
        {"HPS": hps, "ImageReward": image_reward, "CLIP": clip, "PickScore": pickscore},
        mode="joint",
        n_points=N_POINTS,
    )
    if result.best_latent.device.type != "cpu" or result.final_latent.device.type != "cpu":
        raise RuntimeError("selection check left CPU")
    trace = [
        {
            "index": row["index"],
            "losses": {name: float(row["losses"][name]) for name, _ in REWARD_WEIGHTS},
            "weighted_reward_loss": float(row["weighted_reward_loss"]),
        }
        for row in result.trace
    ]
    record = selection_record(trace, result.best_index)
    if not record["differs_from_imagereward_only"]:
        raise RuntimeError(
            "manufactured joint selection matched ImageReward-only; the saved latent is not using the joint weights"
        )
    deltas = component_deltas(trace[0]["losses"], trace[result.best_index]["losses"])
    if deltas["HPS"] >= 0 or deltas["ImageReward"] <= 0:
        raise RuntimeError("manufactured joint best did not trade ImageReward for HPS")
    if not torch.equal(result.best_image, result.best_latent):
        raise RuntimeError("saved best image is not the selected latent frame")
    return {
        "kind": "manufactured_tensors",
        "measured_sd_turbo": False,
        "gpu_path_executed": False,
        "mps_touched": False,
        "call": TRAJECTORY_CALL,
        "joint_best_index": result.best_index,
        "imagereward_only_best_index": record["imagereward_only_best_index"],
        "indices_differ": True,
        "component_deltas_at_joint_best": deltas,
        "selection": record,
        "visual_pass": None,
        "phase_a_passed": None,
        "equal_cat_scored": False,
        "clears_random_0_6135": False,
        "note": (
            "On these tensors the joint best (HPS weight 5) is a worse ImageReward frame "
            "than the ImageReward-only best. The PNG and z_best follow the joint index."
        ),
    }


def post_hoc_critique(labels_path: Path | None = None) -> dict:
    """Failure-label sentences as Read metadata. They do not replace GATE_PROMPTS."""
    path = labels_path or (
        HERE.parents[1] / "artifacts" / "gate_binding_failure_labels_2026-12-01" / "labels.json"
    )
    base = {
        "role": "post_hoc_critique_metadata",
        "replaces_gate_prompts": False,
        "used_as_generation_prompt": False,
        "equal_cat_scored": False,
        "official_gate_digest_sha256": GATE_DIGEST,
    }
    if not path.is_file():
        base["attached"] = False
        base["n"] = 0
        base["reason"] = "labels file absent on this machine"
        return base
    payload = json.loads(path.read_text())
    if payload.get("replaces_gate_prompts") is not False:
        raise ValueError("failure labels must not replace the 15 gate prompts")
    digest = payload.get("official_gate_digest_sha256")
    if digest not in (None, GATE_DIGEST):
        raise ValueError("failure-label digest does not match the official gate")
    by_id = {item.get("prompt_id"): item for item in payload.get("items") or []}
    rows = []
    for row in GATE_PROMPTS:
        item = by_id.get(row["prompt_id"])
        if not isinstance(item, dict):
            raise ValueError(f"post-hoc critique missing {row['prompt_id']}")
        if item.get("official_text") != row["text"]:
            raise ValueError(f"{row['prompt_id']} critique text does not match the official prompt")
        if item.get("replaces_official_prompt") is not False:
            raise ValueError(f"{row['prompt_id']} critique tried to replace the prompt")
        critique = item.get("binding_critique")
        if not isinstance(critique, str) or not critique.strip():
            raise ValueError(f"{row['prompt_id']} critique sentence missing")
        rows.append(
            {
                "prompt_id": row["prompt_id"],
                "failure_modes": list(item.get("failure_modes") or []),
                "binding_critique": critique.strip(),
                "replaces_official_prompt": False,
            }
        )
    if len(rows) != len(GATE_PROMPTS):
        raise ValueError("post-hoc critique must cover the official 15 prompts")
    if gate_digest() != GATE_DIGEST:
        raise ValueError("attaching critique changed the official gate digest")
    base.update(
        {
            "attached": True,
            "source": str(path),
            "model": payload.get("model"),
            "spend_usd": payload.get("spend_usd"),
            "n": len(rows),
            "items": rows,
        }
    )
    return base


def score_row(*, index: int, row: dict, seed: int, best_index: int, updates: int,
              trace: list[dict], identity_name: str, best_name: str) -> dict:
    identity_losses = trace[0]["losses"]
    best_losses = trace[best_index]["losses"]
    selection = selection_record(trace, best_index)
    spec = planned_inits()[row["prompt_id"]]
    if spec["schedule_seed"] != seed:
        raise ValueError(f"{row['prompt_id']} score seed does not match the schedule")
    return {
        "ok": True,
        "index": index,
        "prompt_id": row["prompt_id"],
        "category": row["category"],
        "text": row["text"],
        "seed": seed,
        "z0_init": spec["z0_init"],
        "z0_batched_shape": list(spec["batched_shape"]),
        "schedule_seed_draws_z0": spec["schedule_seed_draws_z0"],
        "teacher_seed": spec["teacher_seed"],
        "teacher_sha256": spec["teacher_sha256"],
        "noun_gate_left_randn": spec["noun_gate_left_randn"],
        "initial_npy_used": False,
        "pipeline_seed": PIPE_SEED,
        "best_index": best_index,
        "joint_best_idx": selection["joint_best_idx"],
        "ir_best_idx": selection["ir_best_idx"],
        "updates": updates,
        "selection": selection,
        "identity_losses": {name: float(identity_losses[name]) for name, _ in REWARD_WEIGHTS},
        "best_losses": {name: float(best_losses[name]) for name, _ in REWARD_WEIGHTS},
        "component_deltas": component_deltas(identity_losses, best_losses),
        "identity_weighted_reward_loss": float(trace[0]["weighted_reward_loss"]),
        "best_weighted_reward_loss": float(trace[best_index]["weighted_reward_loss"]),
        "weighted_loss_drop_is_not_a_pass": True,
        "identity_png": identity_name,
        "best_png": best_name,
        "binding_nouns": list(BINDING_NOUNS.get(row["prompt_id"], [])),
        "noun_gate": noun_gate_slot(row["prompt_id"]),
        "phase_a_passed": None,
        "equal_cat_scored": False,
        "trace": trace,
    }


def score_envelope(results: list[dict], failures: list[dict], status: str) -> dict:
    return {
        "schema": SCORE_SCHEMA,
        "status": status,
        "equal_cat_scored": False,
        "clears_random_0_6135": False,
        "equal_cat_random": RANDOM_EQUAL_CAT,
        "equal_cat_teacher": TEACHER_EQUAL_CAT,
        "phase_a_passed": None,
        "n_ok": len(results),
        "n_failed": len(failures),
        "reward_names": [name for name, _ in REWARD_WEIGHTS],
        "noun_gate": {
            "required_prompt_ids": list(REQUIRED_NOUN_IDS),
            "rule": (
                "Phase A passes only when visual_pass is true for every required prompt. "
                "null is not a pass. A drop in weighted loss or in any component loss is not a pass."
            ),
            "n_required": len(REQUIRED_NOUN_IDS),
            "n_visually_passed": None,
            "phase_a_passed": None,
        },
        "results": results,
        "failures": failures,
    }


def assert_score_envelope(payload: dict) -> None:
    names = [name for name, _ in REWARD_WEIGHTS]
    if payload.get("schema") != SCORE_SCHEMA:
        raise ValueError("score schema drifted")
    if payload.get("equal_cat_scored") is not False or payload.get("clears_random_0_6135") is not False:
        raise ValueError("kernel scores must not claim Equal-cat")
    if payload.get("phase_a_passed") is not None:
        raise ValueError("kernel scores must leave phase_a_passed null")
    gate = payload.get("noun_gate") or {}
    if gate.get("required_prompt_ids") != list(REQUIRED_NOUN_IDS):
        raise ValueError("noun gate ids drifted")
    if gate.get("n_visually_passed") is not None or gate.get("phase_a_passed") is not None:
        raise ValueError("noun gate visual count must stay null in kernel output")
    if payload.get("reward_names") != names:
        raise ValueError("reward name order drifted")
    if payload.get("n_ok") != len(payload.get("results") or []):
        raise ValueError("n_ok does not match results")
    if payload.get("n_failed") != len(payload.get("failures") or []):
        raise ValueError("n_failed does not match failures")
    for row in payload.get("results") or []:
        if row.get("phase_a_passed") is not None or row.get("equal_cat_scored") is not False:
            raise ValueError(f"{row.get('prompt_id')} claimed a pass inside kernel scores")
        slot = row.get("noun_gate") or {}
        if slot.get("visual_pass") is not None or slot.get("visual_verdict") is not None:
            raise ValueError(f"{row.get('prompt_id')} visual_pass must stay null")
        if slot.get("reward_delta_is_not_a_pass") is not True:
            raise ValueError("reward delta flag missing")
        if row.get("weighted_loss_drop_is_not_a_pass") is not True:
            raise ValueError("weighted loss flag missing")
        selection = row.get("selection") or {}
        if selection.get("objective") != "weighted_reward_loss":
            raise ValueError(f"{row.get('prompt_id')} best latent was not selected by weighted reward loss")
        if selection.get("selected_index") != row.get("best_index"):
            raise ValueError(f"{row.get('prompt_id')} selection index does not match best_index")
        if row.get("joint_best_idx") != row.get("best_index") or selection.get("joint_best_idx") != row.get("best_index"):
            raise ValueError(f"{row.get('prompt_id')} joint_best_idx was not logged beside best_index")
        if "ir_best_idx" not in row or row.get("ir_best_idx") != selection.get("ir_best_idx"):
            raise ValueError(f"{row.get('prompt_id')} ir_best_idx was not logged")
        if selection.get("imagereward_only_is_not_the_selection_key") is not True:
            raise ValueError(f"{row.get('prompt_id')} ImageReward was treated as the selection key")
        if selection.get("regularizer_excluded") is not True:
            raise ValueError(f"{row.get('prompt_id')} regularizer leaked into selection")
        expected_weights = {name: weight for name, weight in REWARD_WEIGHTS}
        if selection.get("weights") != expected_weights:
            raise ValueError(f"{row.get('prompt_id')} selection weights drifted")
        spec = planned_inits()[row["prompt_id"]]
        if row.get("z0_init") != spec["z0_init"]:
            raise ValueError(f"{row.get('prompt_id')} z0 init drifted from the warm-start plan")
        if row.get("z0_batched_shape") != [1, 4, 64, 64]:
            raise ValueError(f"{row.get('prompt_id')} z0 batch is not (1, 4, 64, 64)")
        if row.get("initial_npy_used") is not False:
            raise ValueError(f"{row.get('prompt_id')} used initial.npy")
        if row["prompt_id"] in warmstart_init.NOUN_RANDN_IDS:
            if row.get("z0_init") != "torch.randn" or row.get("teacher_seed") is not None:
                raise ValueError(f"{row.get('prompt_id')} noun gate must stay randn")
            if row.get("noun_gate_left_randn") is not True:
                raise ValueError(f"{row.get('prompt_id')} noun gate was given a teacher latent")
        if row.get("z0_init") == "teacher.npy" and row.get("schedule_seed_draws_z0") is not False:
            raise ValueError(f"{row.get('prompt_id')} schedule seed drew a teacher warm start")
        traced = row.get("trace")
        if traced:
            recomputed = selection_record(traced, row["best_index"])
            if recomputed["imagereward_only_best_index"] != selection.get("imagereward_only_best_index"):
                raise ValueError(f"{row.get('prompt_id')} ImageReward-only index was not logged from the trace")
            if recomputed["ir_best_idx"] != row.get("ir_best_idx") or recomputed["joint_best_idx"] != row.get("joint_best_idx"):
                raise ValueError(f"{row.get('prompt_id')} joint_best_idx or ir_best_idx drifted from the trace")
            if recomputed["differs_from_imagereward_only"] != selection.get("differs_from_imagereward_only"):
                raise ValueError(f"{row.get('prompt_id')} joint-vs-ImageReward flag drifted")
        for side in ("identity_losses", "best_losses", "component_deltas"):
            losses = row.get(side) or {}
            if list(losses) != names:
                raise ValueError(f"{row.get('prompt_id')} {side} keys drifted")


def _schema_self_check() -> None:
    if set(REQUIRED_NOUN_IDS) != set(BINDING_NOUNS):
        raise ValueError("required noun ids drifted from BINDING_NOUNS")
    if set(ATTRIBUTE_SLOTS) != {row["prompt_id"] for row in GATE_PROMPTS}:
        raise ValueError("attribute slots do not cover the 15 gate prompts")
    for prompt_id in REQUIRED_NOUN_IDS:
        slot = noun_gate_slot(prompt_id)
        if not slot["required_for_phase_a"] or not slot["nouns"] or slot["visual_pass"] is not None:
            raise ValueError(f"{prompt_id} is not a null visual noun-gate slot")
    trace = [
        {"losses": {name: 1.0 for name, _ in REWARD_WEIGHTS}, "weighted_reward_loss": 1.0},
        {"losses": {name: 0.5 for name, _ in REWARD_WEIGHTS}, "weighted_reward_loss": 0.5},
    ]
    built = score_row(
        index=0,
        row=GATE_PROMPTS[0],
        seed=seed_for(0),
        best_index=1,
        updates=1,
        trace=trace,
        identity_name="00_identity.png",
        best_name="00_best.png",
    )
    envelope = score_envelope([built], [], status="schema_self_check")
    assert_score_envelope(envelope)
    logged = envelope["results"][0]
    if logged["joint_best_idx"] != 1 or logged["ir_best_idx"] != 1:
        raise ValueError("score row did not log joint_best_idx and ir_best_idx")
    if envelope["results"][0]["component_deltas"]["HPS"] != -0.5:
        raise ValueError("component delta sign drifted")
    if envelope["equal_cat_scored"] is not False or envelope["phase_a_passed"] is not None:
        raise ValueError("schema self-check claimed a score")


def scores_schema_doc() -> dict:
    """Field contract for scores.json. This document is not a measurement."""
    return {
        "schema": "short-reno-gate-warmstart-scores-schema-v1",
        "scores_file_schema": SCORE_SCHEMA,
        "measured_run": False,
        "gpu_path_executed": False,
        "equal_cat_scored": False,
        "clears_random_0_6135": False,
        "phase_a_passed": None,
        "reward_names": [name for name, _ in REWARD_WEIGHTS],
        "noun_gate_required_prompt_ids": list(REQUIRED_NOUN_IDS),
        "attribute_slots": {key: list(value) for key, value in ATTRIBUTE_SLOTS.items()},
        "required_top_level": [
            "schema",
            "status",
            "equal_cat_scored",
            "clears_random_0_6135",
            "phase_a_passed",
            "n_ok",
            "n_failed",
            "reward_names",
            "noun_gate",
            "results",
            "failures",
        ],
        "required_row_fields": [
            "prompt_id",
            "identity_losses",
            "best_losses",
            "component_deltas",
            "identity_weighted_reward_loss",
            "best_weighted_reward_loss",
            "selection",
            "joint_best_idx",
            "ir_best_idx",
            "z0_init",
            "z0_batched_shape",
            "noun_gate",
            "phase_a_passed",
            "equal_cat_scored",
            "trace",
        ],
        "component_delta_definition": "best_loss minus identity_loss for HPS, ImageReward, CLIP, and PickScore. Negative means the loss fell. It does not set visual_pass.",
        "null_rules": [
            "phase_a_passed stays null in kernel output",
            "noun_gate.visual_pass and visual_verdict stay null in kernel output",
            "noun_gate.n_visually_passed stays null in kernel output",
            "equal_cat_scored stays false",
            "clears_random_0_6135 stays false",
            "a component or weighted loss drop does not set visual_pass",
            "best_index is the argmin of weighted_reward_loss (HPS*5 + ImageReward*1 + CLIP*1 + PickScore*0.05)",
            "every result row logs joint_best_idx and ir_best_idx, including when the two indices are equal",
            "ir_best_idx is the ImageReward-only argmin and is not the saved latent",
        ],
    }


def output_dir() -> Path:
    kaggle = Path("/kaggle/working")
    if kaggle.is_dir():
        return kaggle / "short_reno_gate_warmstart"
    return HERE.parents[1] / "artifacts" / "kaggle_short_reno_gate_warmstart_dryrun"


def cuda_available() -> bool:
    """True only for CUDA. Does not query MPS and does not allocate a device."""
    try:
        import torch
    except ImportError:
        return False
    return bool(torch.cuda.is_available())


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    digest.update(path.read_bytes())
    return digest.hexdigest()


def assert_plan_files() -> None:
    if len(GATE_PROMPTS) != 15:
        raise ValueError("gate prompt list must stay 15")
    categories = [row["category"] for row in GATE_PROMPTS]
    if categories != ["color"] * 5 + ["shape"] * 5 + ["texture"] * 5:
        raise ValueError(f"gate order must be 5 color, 5 shape, 5 texture; got {categories}")
    if len({row["prompt_id"] for row in GATE_PROMPTS}) != 15:
        raise ValueError("duplicate gate prompt id")
    if gate_digest() != GATE_DIGEST:
        raise ValueError(f"gate digest {gate_digest()} != {GATE_DIGEST}")
    if [name for name, _ in REWARD_WEIGHTS] != ["HPS", "ImageReward", "CLIP", "PickScore"]:
        raise ValueError("reward order drifted")
    if N_POINTS != 50:
        raise ValueError(f"gate must stay on the 50-point teacher budget, got {N_POINTS}")
    meta_path = HERE / "kernel-metadata.json"
    meta = json.loads(meta_path.read_text())
    expected_meta = {
        "id": "alinikkhah2001/reno-short-multireward-gate-warmstart-v1",
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": True,
        "machine_shape": "NvidiaTeslaT4",
        "dataset_sources": [],
        "code_file": "short_reno_gate_warmstart.ipynb",
    }
    for key, value in expected_meta.items():
        if meta.get(key) != value:
            raise ValueError(f"kernel-metadata {key}={meta.get(key)!r} != {value!r}")
    for name, digest in MODULE_SHA256.items():
        got = _sha256(HERE / name)
        if got != digest:
            raise ValueError(f"{name} sha256 drifted: {got}")
    sibling = HERE.parents[0] / "kaggle_short_tto_priority" / "short_tto_entry.py"
    if sibling.is_file():
        sys.path.insert(0, str(sibling.parent))
        import short_tto_entry as ir_entry

        theirs = [
            {"prompt_id": row["prompt_id"], "category": row["category"], "text": row["text"]}
            for row in ir_entry.GATE_PROMPTS
        ]
        ours = [
            {"prompt_id": row["prompt_id"], "category": row["category"], "text": row["text"]}
            for row in GATE_PROMPTS
        ]
        if theirs != ours or ir_entry.GATE_DIGEST != GATE_DIGEST:
            raise ValueError("gate list drifted from the ImageReward kernel entry")
    _schema_self_check()
    check = manufactured_selection_check()
    if check["joint_best_index"] == check["imagereward_only_best_index"] or check["indices_differ"] is not True:
        raise ValueError("joint selection did not diverge from ImageReward-only on the manufactured tensors")
    if check["mps_touched"] or check["measured_sd_turbo"] or check["equal_cat_scored"]:
        raise ValueError("selection check touched a model or claimed a score")


def plan_payload(cuda: bool) -> dict:
    return {
        "schema": "short-reno-gate-warmstart-plan-v1",
        "ts": datetime.now(timezone.utc).isoformat(),
        "pushed": False,
        "gpu_path_executed": False,
        "held_out_vqa": False,
        "equal_cat_scored": False,
        "clears_random_0_6135": False,
        "equal_cat_random": RANDOM_EQUAL_CAT,
        "equal_cat_teacher": TEACHER_EQUAL_CAT,
        "not_sufficient_for_equal_cat": (
            "Phase A is 15 prompts x 1 seed. Equal-cat is the mean of three category means, "
            "each over 5 prompts x 12 seeds. Do not compare these scores to 0.6135."
        ),
        "status": "cuda_ready" if cuda else "cpu_dry_run",
        "cuda": cuda,
        "kernel_id": "alinikkhah2001/reno-short-multireward-gate-warmstart-v1",
        "replaces_primary_autopush": False,
        "manual_push_only": True,
        "primary_kernel_id": "alinikkhah2001/reno-short-multireward-gate-v1",
        "primary_kernel_path": "notebooks/kaggle_short_reno_gate",
        "do_not_push_while_gpu_remaining_is_0": True,
        "do_not_push_before": "2026-12-05T00:00:00",
        "push_command": "artifacts/kaggle_accounts/kaggle_as.sh primary kernels push -p notebooks/kaggle_short_reno_gate_warmstart",
        "push_when": (
            "Manual only, after the from-scratch gate download and a Read that fails on "
            "color_val:12, color_val:281, shape_val:91, or texture_val:30. "
            "src/push_reno_gate_when_quota.py must not call this command."
        ),
        "not_this_kernel": (
            "The autopush target remains alinikkhah2001/reno-short-multireward-gate-v1 "
            "(torch.randn, 50 points). alinikkhah2001/reno-short-tto-priority-v1 is "
            "ImageReward-only Adam and is not this screen."
        ),
        "call": TRAJECTORY_CALL,
        "best_latent_selection": {
            "objective": "argmin of weighted_reward_loss",
            "formula": "HPS*5 + ImageReward*1 + CLIP*1 + PickScore*0.05",
            "weights": {name: weight for name, weight in REWARD_WEIGHTS},
            "regularizer_excluded": True,
            "imagereward_only_is_logged_not_selected": True,
        },
        "n_points": N_POINTS,
        "updates": N_POINTS - 1,
        "mode": "joint",
        "rewards": {name: weight for name, weight in REWARD_WEIGHTS},
        "optimizer": {"name": "SGD", "lr": 5, "momentum": 0.9, "nesterov": True},
        "grad_clip": 0.1,
        "regularizer_weight": 0.01,
        "guidance_scale": 0.0,
        "num_inference_steps": 1,
        "resolution": 512,
        "budget_rationale": {
            "raised_from_n_points": 10,
            "teacher_n_points": 50,
            "teacher_updates": 49,
            "why": (
                "Landed color_val:281 teacher seed 4893686914086676541 is joint, "
                "50 points, best index 43, and the PNG shows traffic-signal housings. "
                "Indices 0-9 never score that frame. The local 8-step ImageReward pair "
                "of the same prompt produced lanterns. The other four landed gate-prompt "
                "teachers select best indices 46, 48, 49, and 48."
            ),
            "teacher_png": (
                "artifacts/gate_teacher_upper_bound_2026-12-01/"
                "color_val_281__4893686914086676541.png"
            ),
            "read_notes": "artifacts/gate_teacher_upper_bound_2026-12-01/read_notes.json",
            "settings_matched_to_teacher": {
                "mode": "joint",
                "optimizer": "SGD",
                "lr": 5,
                "momentum": 0.9,
                "nesterov": True,
                "grad_clip": 0.1,
                "regularizer_weight": 0.01,
                "guidance_scale": 0.0,
                "num_inference_steps": 1,
                "resolution": 512,
                "rewards": {name: weight for name, weight in REWARD_WEIGHTS},
            },
            "t4_optimization_seconds": TEACHER_OPT_SECONDS,
            "phase_a_gpu_hours": {
                "n_prompts": len(GATE_PROMPTS),
                "hours_at_p50": round(len(GATE_PROMPTS) * TEACHER_OPT_SECONDS["p50"] / 3600, 3),
                "hours_at_p90": round(len(GATE_PROMPTS) * TEACHER_OPT_SECONDS["p90"] / 3600, 3),
                "hours_at_max": round(len(GATE_PROMPTS) * TEACHER_OPT_SECONDS["max"] / 3600, 3),
                "excludes_model_load": True,
            },
        },
        "dtype": "float16",
        "memsave": True,
        "base_seed": BASE_SEED,
        "pipeline_seed": PIPE_SEED,
        "seed_list": seed_list(),
        "sd_turbo_revision": SD_TURBO_REVISION,
        "reno_commit": RENO_COMMIT,
        "gate_digest_sha256": GATE_DIGEST,
        "machine_shape": "NvidiaTeslaT4",
        "enable_tpu": False,
        "enable_internet": True,
        "dataset_sources": [],
        "wall_seconds": WALL_SECONDS,
        "binding_nouns": BINDING_NOUNS,
        "scores_schema": SCORE_SCHEMA,
        "attribute_slots": {key: list(value) for key, value in ATTRIBUTE_SLOTS.items()},
        "pass_rule": (
            "Human read of the 15 identity-vs-best PNGs. Phase A passes only if the prompts "
            "ImageReward left unbound gain the missing noun: bird in color_val:136, square tin "
            "in shape_val:83, separate volcano in shape_val:181. Weighted-loss or ImageReward "
            "delta alone is not a pass. phase_a_passed stays null in this file."
        ),
        "phase_a_passed": None,
        "gate_prompts": list(GATE_PROMPTS),
        "artifacts": {
            "plan": "plan.json",
            "scores_schema": "scores_schema.json",
            "selection_check": "selection_check.json",
            "post_hoc_critique": "post_hoc_critique.json",
            "scores": "scores.json",
            "summary": "summary.json",
            "images": "images/{index:02d}_identity.png and images/{index:02d}_best.png",
            "latents": "images/{index:02d}_latents.pt (partial file written after each scored point)",
            "failures": "failures.json",
        },
        "follow_on": "src/equal_cat_blip_vqa_followon.py consumes scores.json only after a visual pass, then the 12 manifest seeds",
    }


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n")
    tmp.replace(path)


def write_plan(cuda: bool) -> Path:
    assert_plan_files()
    out = output_dir()
    out.mkdir(parents=True, exist_ok=True)
    path = out / "plan.json"
    critique = post_hoc_critique()
    payload = plan_payload(cuda)
    table = [planned_inits()[row["prompt_id"]] for row in GATE_PROMPTS]
    payload["role"] = "dec5_fallback_if_from_scratch_fails_on_overlapping_prompts_only"
    payload["primary_z0_init"] = "torch.randn"
    payload["z0_init"] = table
    payload["warm_start_prompt_ids"] = [row["prompt_id"] for row in table if row["z0_init"] == "teacher.npy"]
    payload["randn_prompt_ids"] = [row["prompt_id"] for row in table if row["z0_init"] == "torch.randn"]
    payload["noun_gate_left_randn"] = list(warmstart_init.NOUN_RANDN_IDS)
    payload["batch_rule"] = (
        "teacher.npy is float32 (4, 64, 64). np.expand_dims(array, 0) yields (1, 4, 64, 64) "
        "before the float16 CUDA move. Two seeds are not stacked. initial.npy is not loaded."
    )
    payload["fallback_rule"] = (
        "Manual push only after the from-scratch 50-point gate is downloaded and a Read "
        "fails on color_val:12, color_val:281, shape_val:91, or texture_val:30. "
        "Do not push this kernel to retry the bird, the square tin, or the volcano. "
        "Those three stay torch.randn. Loading teacher.npy is not a visual pass and "
        "does not clear 0.6135."
    )
    payload["post_hoc_critique"] = {
        "role": "post_hoc_critique_metadata",
        "replaces_gate_prompts": False,
        "used_as_generation_prompt": False,
        "attached": critique["attached"],
        "n": critique.get("n", 0),
        "artifact": "post_hoc_critique.json",
    }
    write_json(path, payload)
    write_json(out / "scores_schema.json", scores_schema_doc())
    write_json(out / "selection_check.json", manufactured_selection_check())
    write_json(out / "post_hoc_critique.json", critique)
    print(f"wrote {path} cuda={cuda}", flush=True)
    return path


def _run(cmd: list[str], *, cwd: Path | None = None, timeout: int = 600, log: Path | None = None) -> None:
    print("+ " + " ".join(cmd), flush=True)
    result = subprocess.run(cmd, cwd=cwd, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=timeout)
    if log is not None:
        log.parent.mkdir(parents=True, exist_ok=True)
        log.write_text(result.stdout)
    sys.stdout.write(result.stdout[-4000:])
    if result.returncode != 0:
        raise RuntimeError(f"command failed ({result.returncode}): {' '.join(cmd[:6])}")


def _checkout(dest: Path, url: str, commit: str, log: Path) -> None:
    if dest.exists():
        shutil.rmtree(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    _run(["git", "clone", "--no-checkout", url, str(dest)], timeout=300, log=log)
    _run(["git", "-C", str(dest), "checkout", "--detach", commit], timeout=180, log=log)
    head = subprocess.check_output(["git", "-C", str(dest), "rev-parse", "HEAD"], text=True).strip()
    status = subprocess.check_output(
        ["git", "-C", str(dest), "status", "--porcelain", "--untracked-files=all"], text=True
    ).strip()
    if head != commit or status:
        raise RuntimeError(f"{dest.name} is not a clean checkout of {commit}")


def _stage_bpe(log_dir: Path) -> None:
    import urllib.request

    spec = importlib.util.find_spec("hpsv2")
    if spec is None or not spec.submodule_search_locations:
        raise RuntimeError("hpsv2 is not installed")
    target = Path(next(iter(spec.submodule_search_locations))) / "src/open_clip/bpe_simple_vocab_16e6.txt.gz"
    target.parent.mkdir(parents=True, exist_ok=True)
    blob = urllib.request.urlopen(BPE_URL, timeout=60).read()
    if len(blob) != BPE_BYTES or hashlib.sha256(blob).hexdigest() != BPE_SHA256:
        raise RuntimeError("HPS BPE download does not match the staged sha256")
    if target.is_file() and _sha256(target) != BPE_SHA256:
        raise RuntimeError("installed HPS BPE differs from the pinned file")
    if not target.is_file():
        target.write_bytes(blob)
    (log_dir / "hps_bpe_sha256.txt").write_text(BPE_SHA256 + "\n")


def _pin_package(name: str, module_name: str) -> types.ModuleType:
    """Load a checkout submodule without executing the package __init__ (that pulls AestheticLoss)."""
    if name in sys.modules and getattr(sys.modules[name], "__path__", None):
        return sys.modules[name]
    pkg = types.ModuleType(name)
    return pkg


def _load_checkout_class(checkout: Path, package: str, module: str, class_name: str):
    pkg = _pin_package(package, module)
    pkg.__path__ = [str(checkout / package)]
    pkg.__package__ = package
    sys.modules[package] = pkg
    loaded = importlib.import_module(f"{package}.{module}")
    cls = getattr(loaded, class_name)
    source = Path(loaded.__file__).resolve()
    if source != (checkout / package / f"{module}.py").resolve():
        raise RuntimeError(f"unexpected source for {class_name}: {source}")
    return cls


def _clip_img_transform(size: int = 224):
    from torchvision.transforms import CenterCrop, Compose, InterpolationMode, Normalize, Resize

    return Compose(
        [
            Resize(size, interpolation=InterpolationMode.BICUBIC),
            CenterCrop(size),
            Normalize((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)),
        ]
    )


def _save_png(tensor, path: Path) -> None:
    from PIL import Image

    if tensor.ndim != 4 or tensor.shape[0] != 1 or tensor.shape[1] != 3:
        raise ValueError(f"image tensor shape {tuple(tensor.shape)} is not NCHW batch-1 RGB")
    pixels = (tensor.detach().float().cpu().clamp(0, 1).permute(0, 2, 3, 1).numpy()[0] * 255.0).round()
    Image.fromarray(pixels.astype("uint8")).save(path)


def _atomic_torch_save(payload: dict, path: Path) -> None:
    import torch

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def _load_models(checkout: Path, cache: Path):
    import torch
    from diffusers import EulerDiscreteScheduler
    from transformers import AutoProcessor, CLIPModel

    device = torch.device("cuda")
    dtype = torch.float16
    RewardStableDiffusion = _load_checkout_class(checkout, "models", "RewardStableDiffusion", "RewardStableDiffusion")
    HPSLoss = _load_checkout_class(checkout, "rewards", "hps", "HPSLoss")
    ImageRewardLoss = _load_checkout_class(checkout, "rewards", "imagereward", "ImageRewardLoss")
    CLIPLoss = _load_checkout_class(checkout, "rewards", "clip", "CLIPLoss")
    PickScoreLoss = _load_checkout_class(checkout, "rewards", "pickscore", "PickScoreLoss")
    BaseRewardLoss = _load_checkout_class(checkout, "rewards", "base_reward", "BaseRewardLoss")

    pipe = RewardStableDiffusion.from_pretrained(
        "stabilityai/sd-turbo",
        torch_dtype=dtype,
        variant="fp16",
        use_safetensors=True,
        revision=SD_TURBO_REVISION,
        safety_checker=None,
        requires_safety_checker=False,
        memsave=True,
        cache_dir=str(cache),
    ).to(device)
    pipe.set_progress_bar_config(disable=True)
    if not isinstance(pipe.scheduler, EulerDiscreteScheduler) or pipe.scheduler.config.timestep_spacing != "trailing":
        raise RuntimeError("SD-Turbo scheduler is not Euler trailing")

    original_load = torch.load

    def _weights_only(*args, **kwargs):
        kwargs["weights_only"] = True
        return original_load(*args, **kwargs)

    torch.load = _weights_only
    try:
        hps = HPSLoss(5.0, dtype, device, str(cache), memsave=True)
    finally:
        torch.load = original_load
    image_reward = ImageRewardLoss(1.0, dtype, device, str(cache), memsave=True)
    processor = AutoProcessor.from_pretrained(
        "laion/CLIP-ViT-H-14-laion2B-s32B-b79K", cache_dir=str(cache)
    )
    clip = CLIPLoss(1.0, dtype, device, str(cache), processor, memsave=True)

    import memsave_torch.nn

    pick = PickScoreLoss.__new__(PickScoreLoss)
    BaseRewardLoss.__init__(pick, "PickScore", 0.05)
    pick.tokenizer = processor
    # Upstream PickScoreLoss calls AutoModel, which walks the timm registry.
    # The pinned config is a CLIPModel; load that class directly.
    pick_model = CLIPModel.from_pretrained(
        "yuvalkirstain/PickScore_v1", cache_dir=str(cache), use_safetensors=True
    )
    pick.pickscore_model = memsave_torch.nn.convert_to_memory_saving(pick_model).to(device, dtype=dtype)
    pick.pickscore_model.eval()
    BaseRewardLoss.freeze_parameters(pick.pickscore_model.parameters())
    pick.pickscore_model._set_gradient_checkpointing(True)

    bound = [hps, image_reward, clip, pick]
    for obj, (name, weight) in zip(bound, REWARD_WEIGHTS):
        if getattr(obj, "name", None) != name or float(getattr(obj, "weighting", None)) != weight:
            raise RuntimeError(f"reward wiring drifted for {name}")
    scorers = {obj.name: obj for obj in bound}

    def generate(latent, prompt):
        generator = torch.Generator(device=latent.device).manual_seed(PIPE_SEED)
        return pipe.apply(
            latents=latent,
            prompt=prompt,
            generator=generator,
            num_inference_steps=1,
            guidance_scale=0.0,
            height=512,
            width=512,
        )

    def score(name):
        def _score(image, prompt, _name=name):
            return scorers[_name](image, prompt)

        return _score

    return generate, _clip_img_transform(224), {name: score(name) for name, _ in REWARD_WEIGHTS}


def _trace_rows(result) -> list[dict]:
    rows = []
    for row in result.trace:
        rows.append(
            {
                "index": row["index"],
                "losses": {name: float(row["losses"][name]) for name, _ in REWARD_WEIGHTS},
                "weighted_reward_loss": float(row["weighted_reward_loss"]),
                "regularizer": float(row["regularizer"]),
                "gradient_norm_before_clip": row["gradient_norm_before_clip"],
            }
        )
    return rows


def run_cuda(out: Path) -> None:
    import time

    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("run_cuda called without CUDA")
    sys.path.insert(0, str(HERE))
    from reno_teacher import REWARD_WEIGHTS as teacher_weights
    from reno_teacher import run_trajectory

    if tuple(teacher_weights) != tuple(REWARD_WEIGHTS):
        raise RuntimeError(f"vendored REWARD_WEIGHTS drifted: {teacher_weights}")
    source = Path(run_trajectory.__code__.co_filename).resolve()
    if source != (HERE / "reno_teacher.py").resolve():
        raise RuntimeError(f"run_trajectory loaded from {source}")

    work = out.parent
    cache = work / "hf-cache"
    cache.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("HF_HOME", str(cache))
    try:
        _run(
            [sys.executable, "-m", "pip", "install", "--quiet", "-r", str(HERE / "requirements-kaggle.txt")],
            timeout=900,
            log=out / "pip-requirements.log",
        )
        _checkout(work / "memsave_source", MEMSAVE_URL, MEMSAVE_COMMIT, out / "memsave-clone.log")
        _run(
            [sys.executable, "-m", "pip", "install", "--quiet", str(work / "memsave_source")],
            timeout=600,
            log=out / "pip-memsave.log",
        )
        _stage_bpe(out)
        _checkout(work / "reno", RENO_URL, RENO_COMMIT, out / "reno-clone.log")
        generate, preprocess, rewards = _load_models(work / "reno", cache)
    except Exception as exc:
        payload = plan_payload(True)
        payload["status"] = "load_failed"
        payload["error_type"] = type(exc).__name__
        payload["error"] = str(exc)
        payload["traceback"] = traceback.format_exc()[-8000:]
        write_json(out / "summary.json", payload)
        raise

    images = out / "images"
    images.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    results = []
    failures = []
    for index, row in enumerate(GATE_PROMPTS):
        if time.monotonic() - started >= WALL_SECONDS:
            failures.append({"prompt_id": row["prompt_id"], "error_type": "GateDeadline", "error": "wall clock before prompt"})
            break
        seed = seed_for(index)
        spec = planned_inits()[row["prompt_id"]]
        partial = images / f"{index:02d}_latents.partial.pt"
        print(
            f"\n=== [{index + 1}/15] {row['prompt_id']} seed={seed} z0={spec['z0_init']}: {row['text']} ===",
            flush=True,
        )

        def on_point(snapshot, _partial=partial, _row=row, _seed=seed, _index=index, _spec=spec):
            if time.monotonic() - started >= WALL_SECONDS:
                raise TimeoutError("wall clock after a scored point")
            point = snapshot["row"]
            _atomic_torch_save(
                {
                    "partial": True,
                    "prompt_id": _row["prompt_id"],
                    "prompt": _row["text"],
                    "seed": _seed,
                    "z0_init": _spec["z0_init"],
                    "teacher_seed": _spec["teacher_seed"],
                    "index": _index,
                    "best_index": snapshot["best_index"],
                    "updates": snapshot["updates"],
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
            latent, spec = cuda_initial_latent(row["prompt_id"], seed, torch)
            result = run_trajectory(
                latent, row["text"], generate, preprocess, rewards, mode="joint", n_points=N_POINTS, on_point=on_point
            )
            if result.updates != N_POINTS - 1:
                raise RuntimeError(f"expected {N_POINTS - 1} updates, got {result.updates}")
            trace = _trace_rows(result)
            selection = selection_record(trace, result.best_index)
            identity_name = f"{index:02d}_identity.png"
            best_name = f"{index:02d}_best.png"
            _save_png(result.initial_image, images / identity_name)
            _save_png(result.best_image, images / best_name)
            _atomic_torch_save(
                {
                    "partial": False,
                    "z0": result.initial_latent,
                    "z_best": result.best_latent,
                    "z_final": result.final_latent,
                    "prompt": row["text"],
                    "prompt_id": row["prompt_id"],
                    "seed": seed,
                    "z0_init": spec["z0_init"],
                    "teacher_seed": spec["teacher_seed"],
                    "teacher_sha256": spec["teacher_sha256"],
                    "z0_batched_shape": [1, 4, 64, 64],
                    "best_index": result.best_index,
                    "selection": selection,
                },
                images / f"{index:02d}_latents.pt",
            )
            partial.unlink(missing_ok=True)
            built = score_row(
                index=index,
                row=row,
                seed=seed,
                best_index=result.best_index,
                updates=result.updates,
                trace=trace,
                identity_name=identity_name,
                best_name=best_name,
            )
            results.append(built)
            try:
                assert_score_envelope(score_envelope(results, failures, status="in_progress"))
            except Exception:
                results.pop()
                raise
        except Exception as exc:
            failures.append(
                {
                    "ok": False,
                    "index": index,
                    "prompt_id": row["prompt_id"],
                    "seed": seed,
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                    "traceback": traceback.format_exc()[-4000:],
                }
            )
            print(f"FAILED {row['prompt_id']}: {type(exc).__name__}: {exc}", flush=True)
            if isinstance(exc, (TimeoutError, torch.cuda.OutOfMemoryError)):
                break
        write_json(out / "scores.json", score_envelope(results, failures, status="in_progress"))

    payload = plan_payload(True)
    payload["gpu_path_executed"] = True
    payload["n_ok"] = len(results)
    payload["n_failed"] = len(failures)
    payload["results"] = results
    payload["failures"] = failures
    payload["elapsed_seconds"] = time.monotonic() - started
    payload["phase_a_passed"] = None
    payload["equal_cat_scored"] = False
    payload["clears_random_0_6135"] = False
    payload["scores_schema"] = SCORE_SCHEMA
    if failures and results:
        payload["status"] = "cuda_partial"
    elif failures:
        payload["status"] = "cuda_failed"
    else:
        payload["status"] = "cuda_complete"
    envelope = score_envelope(results, failures, status=payload["status"])
    assert_score_envelope(envelope)
    write_json(out / "summary.json", payload)
    write_json(out / "scores.json", envelope)
    if failures:
        write_json(out / "failures.json", {"failures": failures})
    print(json.dumps({k: payload[k] for k in ("status", "n_ok", "n_failed", "equal_cat_scored")}, indent=2), flush=True)
    if failures:
        raise SystemExit(1)


def main() -> None:
    cuda = cuda_available()
    path = write_plan(cuda)
    if not cuda:
        print("cpu_dry_run_stop_before_model_download", flush=True)
        return
    run_cuda(path.parent)


if __name__ == "__main__":
    main()
