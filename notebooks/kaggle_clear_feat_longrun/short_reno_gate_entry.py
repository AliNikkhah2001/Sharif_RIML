#!/usr/bin/env python3
"""Kaggle Phase A: joint four-reward ReNO, 50 points, 15 vqav9 gate prompts.

CPU (this machine, or a Kaggle session without CUDA): write plan.json and
stop before git clone, pip, or any weight download. CUDA: clone pinned ReNO,
install the listed deps, and call reno_teacher.run_trajectory in joint mode.

This is the binding screen. It is not Equal-cat BLIP-VQA. Fifteen images
cannot clear 0.6135. Do not push while primary GPU remaining is 0.00h
(refresh 2026-12-05T00:00:00). This file does not poll Kaggle and does not
touch MPS.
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
SCORE_SCHEMA = "short-reno-gate-scores-v2"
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


def prompt_index_for_id(prompt_id: str) -> int:
    for i, row in enumerate(GATE_PROMPTS):
        if row["prompt_id"] == prompt_id:
            return i
    raise KeyError(prompt_id)


def noun_min_multiseed_noise_seeds(prompt_id: str, k: int = 4) -> list[int]:
    """K distinct noise seeds for Dec5 required-noun joint trajectories.

    After each trajectory finishes, decode best and pick argmax noun-min CLIP
    over ATTRIBUTE_SLOTS — not ImageReward. Human Read still required.
    """
    if type(k) is not int or k < 1:
        raise ValueError("k must be a positive int")
    base = seed_for(prompt_index_for_id(prompt_id))
    return [base + 10_000 * (j + 1) for j in range(k)]


def pick_argmax_noun_min(candidates: list[dict]) -> dict:
    """Pick the candidate with the highest min CLIP over noun/slot phrases.

    Each candidate must include either float ``noun_min`` or a non-empty
    ``noun_sims`` / ``slot_sims`` list. Ties keep the earlier candidate.
    """
    if not candidates:
        raise ValueError("need at least one candidate")
    best_i = 0
    best_v = None
    for i, cand in enumerate(candidates):
        if "noun_min" in cand and cand["noun_min"] is not None:
            v = float(cand["noun_min"])
        else:
            sims = cand.get("noun_sims") or cand.get("slot_sims")
            if not sims:
                raise KeyError("candidate missing noun_min and noun_sims/slot_sims")
            v = min(float(s) for s in sims)
        if best_v is None or v > best_v:
            best_v = v
            best_i = i
    return candidates[best_i]


def pick_argmax_blip_slot_product(candidates: list[dict]) -> dict:
    """Pick argmax Disentangled BLIP slot-product (local probe; not Equal-cat 180).

    Each candidate needs ``blip_product`` or a non-empty ``blip_slots`` list.
    Local evidence: merged BLIP-rr mean Δ product +0.523 on 4 prompts; always Read.
    """
    if not candidates:
        raise ValueError("need at least one candidate")
    best_i = 0
    best_v = None
    for i, cand in enumerate(candidates):
        if "blip_product" in cand and cand["blip_product"] is not None:
            v = float(cand["blip_product"])
        else:
            slots = cand.get("blip_slots")
            if not slots:
                raise KeyError("candidate missing blip_product and blip_slots")
            v = 1.0
            for s in slots:
                v *= max(float(s), 1e-8)
        if best_v is None or v > best_v:
            best_v = v
            best_i = i
    return candidates[best_i]


def required_noun_multiseed_plan(k: int = 4, select_after: str = "noun_min_clip_over_slots") -> dict:
    """CPU-only plan for Dec5 multi-seed rerank on REQUIRED_NOUN_IDS.

    ``select_after`` is ``noun_min_clip_over_slots`` (default) or
    ``blip_slot_product`` (local disentangled probe; still not Equal-cat).
    """
    if select_after not in ("noun_min_clip_over_slots", "blip_slot_product"):
        raise ValueError(f"unsupported select_after={select_after}")
    trajectories = []
    for prompt_id in REQUIRED_NOUN_IDS:
        seeds = noun_min_multiseed_noise_seeds(prompt_id, k=k)
        for j, noise_seed in enumerate(seeds):
            trajectories.append(
                {
                    "prompt_id": prompt_id,
                    "prompt_index": prompt_index_for_id(prompt_id),
                    "candidate_index": j,
                    "noun_slots": list(ATTRIBUTE_SLOTS[prompt_id]),
                    "n_points": N_POINTS,
                    "mode": "joint",
                    "pipe_seed": PIPE_SEED,
                    "noise_seed": noise_seed,
                    "select_after": select_after,
                }
            )
    p50 = TEACHER_OPT_SECONDS["p50"]
    return {
        "schema": "gate-nounmin-multiseed-plan-v2",
        "gate_digest": gate_digest(),
        "required_noun_ids": list(REQUIRED_NOUN_IDS),
        "k_candidates_per_required": k,
        "n_trajectories": len(trajectories),
        "est_opt_gpu_hours_p50": round(len(REQUIRED_NOUN_IDS) * k * p50 / 3600.0, 3),
        "select_after": select_after,
        "trajectories": trajectories,
        "not_equal_cat_blip": True,
        "human_read_still_required": True,
        "blip_slot_product_is_not_equal_cat": True,
    }


def multiseed_k_from_env() -> int:
    """``RIML_GATE_MULTISEED_K`` — extra joint seeds for REQUIRED_NOUN_IDS only (default 1)."""
    raw = os.environ.get("RIML_GATE_MULTISEED_K", "1").strip()
    try:
        k = int(raw)
    except ValueError as exc:
        raise ValueError(f"RIML_GATE_MULTISEED_K must be int, got {raw!r}") from exc
    if k < 1:
        raise ValueError("RIML_GATE_MULTISEED_K must be >= 1")
    return k


def extra_required_multiseed_jobs(k: int) -> list[dict]:
    """Jobs beyond the baseline 15×1 seed: candidates j=1..k-1 for required nouns.

    Candidate j=0 is the normal ``seed_for(prompt_index)`` row already in the main loop.
    Alternate seeds use ``noun_min_multiseed_noise_seeds`` (base+10000*(j+1)).
    """
    if k <= 1:
        return []
    jobs = []
    for prompt_id in REQUIRED_NOUN_IDS:
        index = prompt_index_for_id(prompt_id)
        row = GATE_PROMPTS[index]
        seeds = noun_min_multiseed_noise_seeds(prompt_id, k=k)
        for j in range(1, k):
            jobs.append(
                {
                    "prompt_id": prompt_id,
                    "prompt_index": index,
                    "candidate_index": j,
                    "row": row,
                    "noise_seed": seeds[j],
                    "noun_slots": list(ATTRIBUTE_SLOTS[prompt_id]),
                }
            )
    return jobs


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
    return {
        "ok": True,
        "index": index,
        "prompt_id": row["prompt_id"],
        "category": row["category"],
        "text": row["text"],
        "seed": seed,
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
        "schema": "short-reno-gate-scores-schema-v2",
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
    """Prefer explicit env, then Kaggle, then Colab, else local dry-run dir."""
    override = os.environ.get("RIML_GATE_OUT", "").strip()
    if override:
        return Path(override).expanduser().resolve()
    kaggle = Path("/kaggle/working")
    if kaggle.is_dir():
        return kaggle / "short_reno_gate"
    colab = Path("/content")
    if colab.is_dir() and (os.environ.get("COLAB_RELEASE_TAG") or (colab / "drive").is_dir()):
        # Colab: write under /content; notebook copies to Drive after the run.
        return colab / "short_reno_gate"
    return HERE.parents[1] / "artifacts" / "kaggle_short_reno_gate_dryrun"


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
    expected_meta = {
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": True,
        "machine_shape": "NvidiaTeslaT4",
        "dataset_sources": [],
        "code_file": "short_reno_gate.ipynb",
    }
    # Kaggle notebook pushes upload only the .ipynb — sibling metadata is often absent.
    if not meta_path.is_file():
        print(
            "warn: kernel-metadata.json missing under HERE; synthesizing expected GPU plan metadata",
            flush=True,
        )
        meta = {
            "id": "runtime/reno-short-multireward-gate-v1",
            **expected_meta,
            "language": "python",
            "kernel_type": "notebook",
            "is_private": False,
            "competition_sources": [],
            "kernel_sources": [],
            "model_sources": [],
        }
        meta_path.write_text(json.dumps(meta, indent=2) + "\n")
    else:
        meta = json.loads(meta_path.read_text())
    # Owner slug may be primary or a fresh-quota account; only require GPU shape fields.
    kid = str(meta.get("id") or "")
    if "/" not in kid or not kid.endswith("/reno-short-multireward-gate-v1"):
        raise ValueError(f"kernel-metadata id={kid!r} must end with /reno-short-multireward-gate-v1")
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
        "schema": "short-reno-gate-kaggle-plan-v1",
        "ts": datetime.now(timezone.utc).isoformat(),
        "pushed": False,
        "gpu_path_executed": False,
        "held_out_vqa": False,
        "equal_cat_scored": False,
        "clears_random_0_6135": False,
        "equal_cat_random": RANDOM_EQUAL_CAT,
        "equal_cat_teacher": TEACHER_EQUAL_CAT,
        "not_sufficient_for_equal_cat": (
            "Phase A is 15 prompts x 1 seed (plus optional REQUIRED_NOUN multiseed extras "
            "via RIML_GATE_MULTISEED_K). Equal-cat is the mean of three category means, "
            "each over 5 prompts x 12 seeds. Do not compare these scores to 0.6135."
        ),
        "multiseed_k_env": "RIML_GATE_MULTISEED_K",
        "multiseed_k_default": 1,
        "multiseed_k_recommended_for_required_nouns": 4,
        "multiseed_note": (
            "When RIML_GATE_MULTISEED_K>1, after the baseline 15 trajectories the kernel "
            "runs (K-1) extra joint 50-pt seeds for REQUIRED_NOUN_IDS only and writes "
            "multiseed_candidates.json + ms_* PNGs for post-download noun-min/BLIP pick."
        ),
        "status": "cuda_ready" if cuda else "cpu_dry_run",
        "cuda": cuda,
        "kernel_id": "alinikkhah2001/reno-short-multireward-gate-v1",
        "do_not_push_while_gpu_remaining_is_0": True,
        "do_not_push_before": "2026-12-05T00:00:00",
        "push_command": "artifacts/kaggle_accounts/kaggle_as.sh primary kernels push -p notebooks/kaggle_short_reno_gate",
        "not_this_kernel": "alinikkhah2001/reno-short-tto-priority-v1 is ImageReward-only Adam and is not this screen",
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
    """Load a class from a ReNO checkout, forcing the module file under ``checkout``.

    Extra Lane-B rounds used to fail here: baseline checked out
    ``/kaggle/working/reno``, then a nested round checked out
    ``.../clear_feat_longrun/reno`` while ``sys.modules['models.*']`` still
    pointed at the first tree → ``unexpected source for RewardStableDiffusion``.
    Drop stale package/module entries when the path does not match.
    """
    checkout = checkout.resolve()
    expected = (checkout / package / f"{module}.py").resolve()
    mod_name = f"{package}.{module}"
    stale = []
    for key, mod in list(sys.modules.items()):
        if key != package and not key.startswith(package + "."):
            continue
        mod_file = getattr(mod, "__file__", None)
        if mod_file is None:
            # Namespace / pin package — refresh __path__ below.
            continue
        try:
            if Path(mod_file).resolve() != expected and key == mod_name:
                stale.append(key)
            elif not str(Path(mod_file).resolve()).startswith(str(checkout)):
                stale.append(key)
        except OSError:
            stale.append(key)
    for key in stale:
        sys.modules.pop(key, None)
    if package in stale or package not in sys.modules:
        sys.modules.pop(package, None)

    pkg = _pin_package(package, module)
    pkg.__path__ = [str(checkout / package)]
    pkg.__package__ = package
    sys.modules[package] = pkg
    loaded = importlib.import_module(mod_name)
    cls = getattr(loaded, class_name)
    source = Path(loaded.__file__).resolve()
    if source != expected:
        raise RuntimeError(f"unexpected source for {class_name}: {source} (expected {expected})")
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


def _fix_memsave_dropout_sources(memsave_root: Path) -> dict:
    """Rewrite pinned MemSaveDropout: self.train (method) → self.training (bool).

    Upstream commit 154f88c (and current master as of 2026-12-03) still has:
        return dropoutMemSave(x, self.p, self.train)
    which crashes torch.dropout with TypeError. Patch before pip install.
    """
    path = memsave_root / "memsave_torch" / "nn" / "Dropout.py"
    if not path.is_file():
        raise FileNotFoundError(f"missing memsave Dropout.py at {path}")
    text = path.read_text()
    buggy = "return dropoutMemSave(x, self.p, self.train)"
    fixed = "return dropoutMemSave(x, self.p, self.training)"
    n = text.count(buggy)
    if n < 1 and "self.training)" not in text:
        raise RuntimeError(f"memsave Dropout.py has unexpected forward body:\n{text[-400:]}")
    if n:
        path.write_text(text.replace(buggy, fixed))
    after = path.read_text()
    if buggy in after or "dropoutMemSave(x, self.p, self.training)" not in after:
        raise RuntimeError("memsave Dropout.py source patch did not stick")
    return {"path": str(path), "replacements": n, "sha256": _sha256(path)}


def _fix_memsave_conv_backward_sources(memsave_root: Path) -> dict:
    """Pin dtype on memsave Conv backward zeros + casts.

    Upstream ``_MemSaveConv.backward`` builds missing x/weight with
    ``torch.zeros(..., device=ctx.device)`` (default float32). Under FP16 SD-Turbo
    that yields: Input type (cuda.FloatTensor) vs weight type (cuda.HalfTensor).
    Observed 2026-12-03 on Kaggle T4 after dtype_smoke_vae_decode_ok.
    """
    path = memsave_root / "memsave_torch" / "nn" / "functional" / "Conv.py"
    if not path.is_file():
        raise FileNotFoundError(f"missing memsave Conv.py at {path}")
    text = path.read_text()
    marker = "ctx.device = x.device"
    dtype_line = "ctx.dtype = weight.dtype if weight is not None else x.dtype"
    if "ctx.dtype" not in text:
        if marker not in text:
            raise RuntimeError(f"memsave Conv.py missing setup_context device line:\n{text[200:600]}")
        text = text.replace(marker, marker + "\n        " + dtype_line, 1)
    # Replace default float32 zeros with dtype-aware zeros.
    text2 = text
    text2 = text2.replace(
        "x = torch.zeros(ctx.x_shape, device=ctx.device)",
        "x = torch.zeros(ctx.x_shape, device=ctx.device, dtype=getattr(ctx, 'dtype', None) or torch.float16)",
    )
    text2 = text2.replace(
        "weight = torch.zeros(ctx.weight_shape, device=ctx.device)",
        "weight = torch.zeros(ctx.weight_shape, device=ctx.device, dtype=getattr(ctx, 'dtype', None) or torch.float16)",
    )
    # Inject cast before convolution_backward if not already present.
    needle = "grad_x, grad_weight, grad_bias = torch.ops.aten.convolution_backward("
    cast_block = (
        "dtype = weight.dtype\n"
        "        if grad_output.dtype != dtype:\n"
        "            grad_output = grad_output.to(dtype=dtype)\n"
        "        if x.dtype != dtype:\n"
        "            x = x.to(dtype=dtype)\n"
        "        if weight.dtype != dtype:\n"
        "            weight = weight.to(dtype=dtype)\n"
        "        grad_x, grad_weight, grad_bias = torch.ops.aten.convolution_backward("
    )
    if "grad_output = grad_output.to(dtype=dtype)" not in text2:
        if needle not in text2:
            raise RuntimeError("memsave Conv.py missing convolution_backward call")
        text2 = text2.replace(needle, cast_block, 1)
    if text2 != text or "ctx.dtype" in text2:
        path.write_text(text2)
    after = path.read_text()
    if "dtype=getattr(ctx, 'dtype'" not in after and "dtype=ctx.dtype" not in after:
        # Accept either form
        if "grad_output = grad_output.to(dtype=dtype)" not in after:
            raise RuntimeError("memsave Conv.py dtype patch did not stick")
    return {"path": str(path), "sha256": _sha256(path), "has_dtype_cast": "grad_output.to(dtype=dtype)" in after}


def _fix_memsave_zeros_dtype_sources(memsave_root: Path) -> dict:
    """Patch MaxPool/BatchNorm float32 zeros the same way as Conv.

    Upstream also does ``torch.zeros(..., device=ctx.device)`` without dtype in
    MaxPool and BatchNorm backward — same Half/Float landmine under FP16.
    """
    out: dict[str, dict] = {}
    for rel in (
        "memsave_torch/nn/functional/MaxPool.py",
        "memsave_torch/nn/functional/BatchNorm.py",
    ):
        path = memsave_root / rel
        if not path.is_file():
            raise FileNotFoundError(path)
        text = path.read_text()
        marker = "ctx.device = x.device"
        if "ctx.dtype = x.dtype" not in text and marker in text:
            text = text.replace(marker, marker + "\n        ctx.dtype = x.dtype", 1)
        text2 = text.replace(
            "torch.zeros(ctx.x_shape, device=ctx.device)",
            "torch.zeros(ctx.x_shape, device=ctx.device, dtype=getattr(ctx, 'dtype', None) or torch.float16)",
        )
        text2 = text2.replace(
            "torch.zeros(ctx.weight_shape, device=ctx.device)",
            "torch.zeros(ctx.weight_shape, device=ctx.device, dtype=getattr(ctx, 'dtype', None) or torch.float16)",
        )
        if text2 != path.read_text():
            path.write_text(text2)
        after = path.read_text()
        out[rel] = {
            "sha256": _sha256(path),
            "patched_zeros": "dtype=getattr(ctx, 'dtype'" in after,
            "has_ctx_dtype": "ctx.dtype = x.dtype" in after,
        }
        if not out[rel]["patched_zeros"]:
            raise RuntimeError(f"memsave zeros dtype patch failed for {rel}")
    return out


def _monkeypatch_memsave_dropout_class() -> None:
    """Belt-and-suspenders: force installed class to use self.training."""
    import torch
    from memsave_torch.nn.Dropout import MemSaveDropout

    def forward(self, x):
        return torch.dropout(x, self.p, bool(self.training))

    MemSaveDropout.forward = forward  # type: ignore[method-assign]


def _monkeypatch_memsave_conv_backward_dtype() -> None:
    """Runtime belt-and-suspenders for FP16 memsave Conv backward."""
    import torch
    from memsave_torch.nn.functional.Conv import _MemSaveConv

    orig_backward = _MemSaveConv.backward

    @staticmethod
    def backward(ctx, grad_output):  # noqa: ANN001
        # Reimplement with dtype alignment; keep semantics of upstream 154f88c.
        x = weight = None
        current_idx = 0
        if ctx.needs_input_grad[0]:
            weight = ctx.saved_tensors[current_idx]
            current_idx += 1
        if ctx.needs_input_grad[1]:
            x = ctx.saved_tensors[current_idx]
            current_idx += 1
        dtype = getattr(ctx, "dtype", None)
        if dtype is None:
            if weight is not None:
                dtype = weight.dtype
            elif x is not None:
                dtype = x.dtype
            else:
                dtype = grad_output.dtype
        if x is None:
            x = torch.zeros(ctx.x_shape, device=ctx.device, dtype=dtype)
        if weight is None:
            weight = torch.zeros(ctx.weight_shape, device=ctx.device, dtype=dtype)
        if grad_output.dtype != dtype:
            grad_output = grad_output.to(dtype=dtype)
        if x.dtype != dtype:
            x = x.to(dtype=dtype)
        if weight.dtype != dtype:
            weight = weight.to(dtype=dtype)
        grad_x, grad_weight, grad_bias = torch.ops.aten.convolution_backward(
            grad_output,
            x,
            weight,
            [weight.shape[0]] if ctx.bias_exists else None,
            ctx.stride,
            ctx.padding,
            ctx.dilation,
            ctx.transposed,
            ctx.output_padding,
            ctx.groups,
            ctx.needs_input_grad[:3],
        )
        return grad_x, grad_weight, grad_bias, None, None, None, None, None, None

    # Also ensure setup_context records dtype.
    orig_setup = _MemSaveConv.setup_context

    @staticmethod
    def setup_context(ctx, inputs, output):  # noqa: ANN001
        orig_setup(ctx, inputs, output)
        x, weight, *_rest = inputs
        ctx.dtype = weight.dtype if weight is not None else x.dtype

    _MemSaveConv.setup_context = setup_context  # type: ignore[method-assign]
    _MemSaveConv.backward = backward  # type: ignore[method-assign]
    # Keep a reference so linters know orig_backward was considered.
    _MemSaveConv._riml_orig_backward = staticmethod(orig_backward)  # type: ignore[attr-defined]


def _monkeypatch_memsave_zeros_dtype_modules() -> None:
    """Runtime reimplementation of MaxPool/BatchNorm backward with dtype-aware zeros.

    Source patch already rewrites installed files; this covers cases where the
    installed module was imported before the patch or the string replace missed.
    Class names match upstream memsave ``154f88c``: ``_MemSaveMaxPool2d``, ``_MemSaveBatchNorm``.
    """
    import torch
    from memsave_torch.nn.functional.BatchNorm import _MemSaveBatchNorm
    from memsave_torch.nn.functional.MaxPool import _MemSaveMaxPool2d

    @staticmethod
    def maxpool_backward(ctx, grad_output, ignored_grad_indices):  # noqa: ANN001, ARG001
        grad_x = None
        if ctx.needs_input_grad[0]:
            dtype = getattr(ctx, "dtype", None) or grad_output.dtype
            x = torch.zeros(ctx.x_shape, device=ctx.device, dtype=dtype)
            if grad_output.dtype != dtype:
                grad_output = grad_output.to(dtype=dtype)
            grad_x = torch.ops.aten.max_pool2d_with_indices_backward(
                grad_output,
                x,
                ctx.kernel_size,
                ctx.stride,
                ctx.padding,
                ctx.dilation,
                ctx.ceil_mode,
                ctx.indices,
            )
        return grad_x, None, None, None, None, None

    _orig_mp_fwd = _MemSaveMaxPool2d.forward

    @staticmethod
    def maxpool_forward(ctx, x, kernel_size, stride, padding, dilation, ceil_mode):  # noqa: ANN001
        out = _orig_mp_fwd(ctx, x, kernel_size, stride, padding, dilation, ceil_mode)
        ctx.dtype = x.dtype
        return out

    _MemSaveMaxPool2d.forward = maxpool_forward  # type: ignore[method-assign]
    _MemSaveMaxPool2d.backward = maxpool_backward  # type: ignore[method-assign]

    @staticmethod
    def bn_backward(ctx, grad_output):  # noqa: ANN001
        x = weight = None
        current_idx = 0
        if ctx.needs_input_grad[0]:
            weight = ctx.saved_tensors[current_idx]
            current_idx += 1
            if ctx.training:
                x = ctx.saved_tensors[current_idx]
        if ctx.needs_input_grad[3]:
            x = ctx.saved_tensors[current_idx]
        dtype = getattr(ctx, "dtype", None)
        if dtype is None:
            if weight is not None:
                dtype = weight.dtype
            elif x is not None:
                dtype = x.dtype
            else:
                dtype = grad_output.dtype
        if x is None:
            x = torch.zeros(ctx.x_shape, device=ctx.device, dtype=dtype)
        if weight is None:
            weight = torch.zeros(ctx.weight_shape, device=ctx.device, dtype=dtype)
        if grad_output.dtype != dtype:
            grad_output = grad_output.to(dtype=dtype)
        if x.dtype != dtype:
            x = x.to(dtype=dtype)
        if weight.dtype != dtype:
            weight = weight.to(dtype=dtype)
        grad_x, grad_weight, grad_bias = torch.ops.aten.native_batch_norm_backward(
            grad_output,
            x,
            weight,
            ctx.running_mean,
            ctx.running_var,
            ctx.save_mean,
            ctx.save_invstd,
            ctx.training,
            ctx.eps,
            [ctx.needs_input_grad[0], ctx.needs_input_grad[3], ctx.needs_input_grad[4]],
        )
        return grad_x, None, None, grad_weight, grad_bias, None, None, None

    _orig_bn_fwd = _MemSaveBatchNorm.forward

    @staticmethod
    def bn_forward(ctx, x, running_mean, running_var, weight, bias, training, momentum, eps):  # noqa: ANN001
        out = _orig_bn_fwd(ctx, x, running_mean, running_var, weight, bias, training, momentum, eps)
        ctx.dtype = x.dtype
        return out

    _MemSaveBatchNorm.forward = bn_forward  # type: ignore[method-assign]
    _MemSaveBatchNorm.backward = bn_backward  # type: ignore[method-assign]


def _smoke_memsave_dropout() -> dict:
    """Fail closed before SD/reward download if Dropout still passes a method."""
    import torch
    from memsave_torch.nn.Dropout import MemSaveDropout

    layer = MemSaveDropout(0.5).eval()
    x = torch.ones(4)
    try:
        y = layer(x)
    except TypeError as exc:
        raise RuntimeError(
            "memsave Dropout smoke failed (train=method bug still present); "
            f"{type(exc).__name__}: {exc}"
        ) from exc
    if not torch.equal(y, x):
        raise RuntimeError("memsave Dropout eval smoke did not act as identity")
    # Also prove training path accepts bool
    layer.train()
    _ = layer(x)
    return {"ok": True, "p": float(layer.p), "eval_identity": True}


def _replace_broken_memsave_dropout(root) -> int:
    """Swap pinned memsave Dropout that passes self.train (method) into torch.dropout.

    Same candidate patch as src/reno_kaggle_diagnostic.py / heldout_images.py.
    Inlined so the self-contained Kaggle notebook does not need that module.
    """
    import torch

    def is_broken(module):
        return (
            type(module).__module__ == "memsave_torch.nn.Dropout"
            and type(module).__name__ == "MemSaveDropout"
        )

    if is_broken(root):
        raise ValueError("dropout root cannot be replaced in place")
    replacements = {}
    visited = set()

    def visit(module):
        if id(module) in visited:
            return
        visited.add(id(module))
        for name, child in list(module._modules.items()):
            if child is None:
                continue
            if is_broken(child):
                if id(child) not in replacements:
                    replacement = torch.nn.Dropout(p=child.p, inplace=getattr(child, "inplace", False))
                    replacement.train(child.training)
                    replacements[id(child)] = replacement
                setattr(module, name, replacements[id(child)])
            else:
                visit(child)

    visit(root)
    return len(replacements)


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

    # memsave convert inside __init__ can leave mixed dtypes; ReNO/HyperNoise cast
    # with .to(device, dtype) after load. Prefer convert(..., dropout=False) so we
    # never install MemSaveDropout into the pipe (upstream still has self.train bug).
    import memsave_torch.nn as _msnn

    # Re-assert runtime patches in case import path reloaded the modules.
    _monkeypatch_memsave_dropout_class()
    _monkeypatch_memsave_conv_backward_dtype()
    _monkeypatch_memsave_zeros_dtype_modules()

    _orig_convert = _msnn.convert_to_memory_saving

    def _convert_no_dropout(model, *args, **kwargs):
        kwargs.setdefault("dropout", False)
        return _orig_convert(model, *args, **kwargs)

    _msnn.convert_to_memory_saving = _convert_no_dropout
    try:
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
        ).to(device, dtype)
    finally:
        _msnn.convert_to_memory_saving = _orig_convert
    pipe.set_progress_bar_config(disable=True)
    if not isinstance(pipe.scheduler, EulerDiscreteScheduler) or pipe.scheduler.config.timestep_spacing != "trailing":
        raise RuntimeError("SD-Turbo scheduler is not Euler trailing")

    original_load = torch.load

    def _weights_only(*args, **kwargs):
        kwargs["weights_only"] = True
        return original_load(*args, **kwargs)

    import memsave_torch.nn as _msnn_rewards

    _orig_convert_r = _msnn_rewards.convert_to_memory_saving

    def _convert_rewards_no_dropout(model, *args, **kwargs):
        kwargs.setdefault("dropout", False)
        return _orig_convert_r(model, *args, **kwargs)

    _msnn_rewards.convert_to_memory_saving = _convert_rewards_no_dropout
    torch.load = _weights_only
    try:
        hps = HPSLoss(5.0, dtype, device, str(cache), memsave=True)
        image_reward = ImageRewardLoss(1.0, dtype, device, str(cache), memsave=True)
        processor = AutoProcessor.from_pretrained(
            "laion/CLIP-ViT-H-14-laion2B-s32B-b79K", cache_dir=str(cache)
        )
        clip = CLIPLoss(1.0, dtype, device, str(cache), processor, memsave=True)
        pick = PickScoreLoss.__new__(PickScoreLoss)
        BaseRewardLoss.__init__(pick, "PickScore", 0.05)
        pick.tokenizer = processor
        # Upstream PickScoreLoss calls AutoModel, which walks the timm registry.
        # The pinned config is a CLIPModel; load that class directly.
        pick_model = CLIPModel.from_pretrained(
            "yuvalkirstain/PickScore_v1", cache_dir=str(cache), use_safetensors=True
        )
        # Prefer not converting Dropout at all for PickScore; keep other memsave layers.
        pick.pickscore_model = _msnn_rewards.convert_to_memory_saving(
            pick_model, dropout=False
        ).to(device, dtype=dtype)
    finally:
        torch.load = original_load
        _msnn_rewards.convert_to_memory_saving = _orig_convert_r
    pick.pickscore_model.eval()
    BaseRewardLoss.freeze_parameters(pick.pickscore_model.parameters())
    pick.pickscore_model._set_gradient_checkpointing(True)

    # Layer 3: replace any remaining MemSaveDropout modules with nn.Dropout.
    modules = {
        "unet": pipe.unet,
        "vae": pipe.vae,
        "text_encoder": pipe.text_encoder,
        "hps": hps.hps_model,
        "image_reward": image_reward.imagereward_model,
        "clip": clip.clip_model,
        "pickscore": pick.pickscore_model,
    }
    counts = {name: _replace_broken_memsave_dropout(module) for name, module in modules.items()}
    # Re-cast after memsave convert + Dropout surgery (mixed FP32/FP16 is a known crash).
    for name, module in list(modules.items()):
        modules[name] = module.to(device=device, dtype=dtype)
    pipe.unet, pipe.vae, pipe.text_encoder = modules["unet"], modules["vae"], modules["text_encoder"]
    hps.hps_model = modules["hps"]
    image_reward.imagereward_model = modules["image_reward"]
    clip.clip_model = modules["clip"]
    pick.pickscore_model = modules["pickscore"]

    remaining = 0
    for module in modules.values():
        for child in module.modules():
            if (
                type(child).__module__ == "memsave_torch.nn.Dropout"
                and type(child).__name__ == "MemSaveDropout"
            ):
                remaining += 1
    pipe._reno_memsave_dropout_replacements = counts
    pipe._reno_memsave_dropout_remaining = remaining
    print(
        "memsave_dropout_patched",
        json.dumps({"replaced": counts, "remaining_memsave_dropout": remaining}, sort_keys=True),
        flush=True,
    )

    # encode_prompt can yield FP32 embeds after memsave; prepare_latents then upcasts
    # latents to FP32 and UNet (FP16 weights) crashes. Force embeds to pipe dtype.
    _orig_encode_prompt = pipe.encode_prompt

    def _encode_prompt_fp16(*args, **kwargs):
        prompt_embeds, negative_prompt_embeds = _orig_encode_prompt(*args, **kwargs)
        if prompt_embeds is not None:
            prompt_embeds = prompt_embeds.to(dtype=dtype)
        if negative_prompt_embeds is not None:
            negative_prompt_embeds = negative_prompt_embeds.to(dtype=dtype)
        return prompt_embeds, negative_prompt_embeds

    pipe.encode_prompt = _encode_prompt_fp16  # type: ignore[method-assign]

    # Dtype smokes: VAE decode + full apply (text encode + UNet + decode).
    with torch.no_grad():
        z = torch.zeros((1, 4, 64, 64), device=device, dtype=dtype)
        _ = pipe.decode_latents_tensors(z)
    print("dtype_smoke_vae_decode_ok", str(dtype), flush=True)
    z = torch.randn((1, 4, 64, 64), device=device, dtype=dtype, requires_grad=True)
    gen = torch.Generator(device=device).manual_seed(PIPE_SEED)
    img = pipe.apply(
        latents=z,
        prompt="a red bear and a brown book",
        generator=gen,
        num_inference_steps=1,
        guidance_scale=0.0,
        height=512,
        width=512,
    )
    if img.dtype != dtype:
        img = img.to(dtype=dtype)
    _ = img.sum().backward()
    print("dtype_smoke_apply_backward_ok", str(img.dtype), flush=True)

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


# Process-level cache so Lane-B extra seed rounds reuse the already-loaded
# SD-Turbo + reward stack instead of re-pip / re-clone / re-import (which also
# tripped the nested-checkout ``unexpected source`` bug on 2026-12-03).
_RUN_CUDA_MODEL_CACHE: tuple | None = None


def _work_dir(out: Path) -> Path:
    """Stable checkout root for ReNO/memsave — never nest under round_XX/.

    Baseline uses ``RIML_GATE_OUT=/kaggle/working/clear_feat_longrun`` so
    ``out.parent`` is ``/kaggle/working``. Extra rounds set GATE_OUT to
    ``.../round_0N``, which made ``out.parent`` a *different* tree and broke
    ``_load_checkout_class`` against the still-cached baseline modules.
    """
    override = os.environ.get("RIML_WORK_DIR", "").strip()
    if override:
        return Path(override).expanduser().resolve()
    kaggle = Path("/kaggle/working")
    if kaggle.is_dir():
        return kaggle.resolve()
    return out.resolve().parent


def run_cuda(out: Path) -> None:
    import time

    import torch

    global _RUN_CUDA_MODEL_CACHE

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

    work = _work_dir(out)
    # Keep HF weights OUT of /kaggle/working so kernel output zips stay small and
    # downloadable (2026-12-03 ERROR runs wrote ~1.6GB hf-cache into working and
    # CLI output download 403'd / timed out on cache junk).
    cache = Path(os.environ.get("RIML_HF_CACHE", "/kaggle/tmp/riml-hf-cache"))
    try:
        cache.mkdir(parents=True, exist_ok=True)
    except OSError:
        cache = Path("/tmp/riml-hf-cache")
        cache.mkdir(parents=True, exist_ok=True)
    os.environ["HF_HOME"] = str(cache)
    os.environ["HUGGINGFACE_HUB_CACHE"] = str(cache / "hub")
    os.environ["TRANSFORMERS_CACHE"] = str(cache / "transformers")
    os.environ["TORCH_HOME"] = str(cache / "torch")
    print("hf_cache_dir", str(cache), flush=True)
    print("work_dir", str(work), flush=True)

    if _RUN_CUDA_MODEL_CACHE is not None:
        generate, preprocess, rewards = _RUN_CUDA_MODEL_CACHE
        print("reuse_loaded_models", flush=True)
    else:
        try:
            # Kaggle py3.13: image-reward caps protobuf<5 so `pip install -r` dies in
            # the resolver. transformers→tensorflow ships gencode 6.31.1, so runtime
            # must be protobuf 6.x (5.29.5 passes runtime_version import then fails
            # VersionError on attr_value.proto). Order: force protobuf 6.31.1 →
            # base reqs without image-reward → image-reward --no-deps → memsave →
            # force protobuf 6.31.1 again → import check.
            def _force_protobuf(log_name: str) -> None:
                _run(
                    [
                        sys.executable,
                        "-m",
                        "pip",
                        "install",
                        "--quiet",
                        "--upgrade",
                        "--force-reinstall",
                        "--no-deps",
                        "protobuf==6.31.1",
                    ],
                    timeout=300,
                    log=out / log_name,
                )

            _force_protobuf("pip-protobuf-pre.log")
            req_path = HERE / "requirements-kaggle.txt"
            base_reqs = []
            for line in req_path.read_text().splitlines():
                stripped = line.strip()
                if not stripped or stripped.startswith("#"):
                    continue
                if stripped.lower().startswith("image-reward"):
                    continue
                base_reqs.append(stripped)
            _run(
                [sys.executable, "-m", "pip", "install", "--quiet", *base_reqs],
                timeout=900,
                log=out / "pip-requirements-base.log",
            )
            _run(
                [
                    sys.executable,
                    "-m",
                    "pip",
                    "install",
                    "--quiet",
                    "--no-deps",
                    "image-reward==1.5",
                ],
                timeout=600,
                log=out / "pip-image-reward.log",
            )
            # HPS / CLIP reward path needs openai-clip + fairscale (HPSLoss import).
            _run(
                [
                    sys.executable,
                    "-m",
                    "pip",
                    "install",
                    "--quiet",
                    "openai-clip==1.0.1",
                    "ftfy==6.3.1",
                    "regex",
                    "fairscale==0.4.13",
                ],
                timeout=600,
                log=out / "pip-openai-clip.log",
            )
            _checkout(work / "memsave_source", MEMSAVE_URL, MEMSAVE_COMMIT, out / "memsave-clone.log")
            # Layer 1: patch source before install (upstream still ships self.train method bug).
            memsave_src_fix = _fix_memsave_dropout_sources(work / "memsave_source")
            write_json(out / "memsave_dropout_source_patch.json", memsave_src_fix)
            print("memsave_dropout_source_patch", json.dumps(memsave_src_fix), flush=True)
            # Layer 1b: Conv backward float32 zeros vs FP16 weights (2026-12-03 gate ERROR).
            memsave_conv_fix = _fix_memsave_conv_backward_sources(work / "memsave_source")
            write_json(out / "memsave_conv_dtype_source_patch.json", memsave_conv_fix)
            print("memsave_conv_dtype_source_patch", json.dumps(memsave_conv_fix), flush=True)
            memsave_zeros_fix = _fix_memsave_zeros_dtype_sources(work / "memsave_source")
            write_json(out / "memsave_zeros_dtype_source_patch.json", memsave_zeros_fix)
            print("memsave_zeros_dtype_source_patch", json.dumps(memsave_zeros_fix), flush=True)
            _run(
                [sys.executable, "-m", "pip", "install", "--quiet", str(work / "memsave_source")],
                timeout=600,
                log=out / "pip-memsave.log",
            )
            # Layer 2: monkeypatch installed class + smoke before any HF download.
            _monkeypatch_memsave_dropout_class()
            _monkeypatch_memsave_conv_backward_dtype()
            _monkeypatch_memsave_zeros_dtype_modules()
            smoke = _smoke_memsave_dropout()
            write_json(out / "memsave_dropout_smoke.json", smoke)
            print("memsave_dropout_smoke", json.dumps(smoke), flush=True)
            print("memsave_conv_dtype_monkeypatch_ok", flush=True)
            print("memsave_zeros_dtype_monkeypatch_ok", flush=True)
            _force_protobuf("pip-protobuf-post.log")
            _run(
                [
                    sys.executable,
                    "-c",
                    (
                        "from google.protobuf import runtime_version; "
                        "import google.protobuf as p; "
                        "from transformers import AutoProcessor; "
                        "print('protobuf_runtime_ok', p.__version__, runtime_version.__file__); "
                        "print('transformers_autoprocessor_ok', AutoProcessor)"
                    ),
                ],
                timeout=120,
                log=out / "pip-protobuf-check.log",
            )
            _stage_bpe(out)
            _checkout(work / "reno", RENO_URL, RENO_COMMIT, out / "reno-clone.log")
            generate, preprocess, rewards = _load_models(work / "reno", cache)
            _RUN_CUDA_MODEL_CACHE = (generate, preprocess, rewards)
            print("cached_loaded_models", flush=True)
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
    systemic_abort = False
    for index, row in enumerate(GATE_PROMPTS):
        if time.monotonic() - started >= WALL_SECONDS:
            failures.append({"prompt_id": row["prompt_id"], "error_type": "GateDeadline", "error": "wall clock before prompt"})
            break
        seed = seed_for(index)
        partial = images / f"{index:02d}_latents.partial.pt"
        print(f"\n=== [{index + 1}/15] {row['prompt_id']} seed={seed}: {row['text']} ===", flush=True)

        def on_point(snapshot, _partial=partial, _row=row, _seed=seed, _index=index):
            if time.monotonic() - started >= WALL_SECONDS:
                raise TimeoutError("wall clock after a scored point")
            point = snapshot["row"]
            _atomic_torch_save(
                {
                    "partial": True,
                    "prompt_id": _row["prompt_id"],
                    "prompt": _row["text"],
                    "seed": _seed,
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
            generator = torch.Generator(device="cpu").manual_seed(seed)
            latent = torch.randn((1, 4, 64, 64), generator=generator, dtype=torch.float32).to("cuda", dtype=torch.float16)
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
            # Fail closed early on systemic stack bugs so we do not burn 15 identical errors.
            msg = str(exc)
            dtype_mismatch = (
                isinstance(exc, RuntimeError)
                and "should be the same" in msg
                and ("HalfTensor" in msg or "FloatTensor" in msg)
            )
            dropout_bool_bug = "must be bool, not method" in msg
            systemic = (
                isinstance(exc, (TimeoutError, torch.cuda.OutOfMemoryError))
                or dtype_mismatch
                or dropout_bool_bug
            )
            if systemic:
                systemic_abort = True
                print("abort_systemic_error_after_first_failure", type(exc).__name__, flush=True)
                break
        write_json(out / "scores.json", score_envelope(results, failures, status="in_progress"))

    # Optional: extra joint seeds for REQUIRED_NOUN_IDS (env RIML_GATE_MULTISEED_K, default 1).
    # Saves ms_* PNGs/latents for post-download noun-min / BLIP-rr pick. Does not replace
    # the baseline 15 score rows and does not clear Equal-cat.
    ms_k = multiseed_k_from_env()
    ms_candidates: list[dict] = []
    if (
        ms_k > 1
        and not systemic_abort
        and time.monotonic() - started < WALL_SECONDS
    ):
        print(f"\n=== required-noun multiseed extras K={ms_k} ===", flush=True)
        for job in extra_required_multiseed_jobs(ms_k):
            if time.monotonic() - started >= WALL_SECONDS:
                failures.append(
                    {
                        "prompt_id": job["prompt_id"],
                        "error_type": "GateDeadline",
                        "error": "wall clock before multiseed job",
                        "candidate_index": job["candidate_index"],
                    }
                )
                break
            row = job["row"]
            index = job["prompt_index"]
            seed = job["noise_seed"]
            j = job["candidate_index"]
            tag = f"ms_{index:02d}_c{j}"
            partial = images / f"{tag}_latents.partial.pt"
            print(
                f"\n=== multiseed {row['prompt_id']} c{j} seed={seed}: {row['text']} ===",
                flush=True,
            )

            def on_point_ms(snapshot, _partial=partial, _row=row, _seed=seed, _index=index, _j=j):
                if time.monotonic() - started >= WALL_SECONDS:
                    raise TimeoutError("wall clock after a scored point")
                point = snapshot["row"]
                _atomic_torch_save(
                    {
                        "partial": True,
                        "multiseed": True,
                        "candidate_index": _j,
                        "prompt_id": _row["prompt_id"],
                        "prompt": _row["text"],
                        "seed": _seed,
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
                generator = torch.Generator(device="cpu").manual_seed(seed)
                latent = torch.randn(
                    (1, 4, 64, 64), generator=generator, dtype=torch.float32
                ).to("cuda", dtype=torch.float16)
                result = run_trajectory(
                    latent,
                    row["text"],
                    generate,
                    preprocess,
                    rewards,
                    mode="joint",
                    n_points=N_POINTS,
                    on_point=on_point_ms,
                )
                if result.updates != N_POINTS - 1:
                    raise RuntimeError(f"expected {N_POINTS - 1} updates, got {result.updates}")
                best_name = f"{tag}_best.png"
                identity_name = f"{tag}_identity.png"
                _save_png(result.initial_image, images / identity_name)
                _save_png(result.best_image, images / best_name)
                _atomic_torch_save(
                    {
                        "partial": False,
                        "multiseed": True,
                        "candidate_index": j,
                        "z0": result.initial_latent,
                        "z_best": result.best_latent,
                        "z_final": result.final_latent,
                        "prompt": row["text"],
                        "prompt_id": row["prompt_id"],
                        "seed": seed,
                        "best_index": result.best_index,
                    },
                    images / f"{tag}_latents.pt",
                )
                partial.unlink(missing_ok=True)
                ms_candidates.append(
                    {
                        "prompt_id": row["prompt_id"],
                        "prompt_index": index,
                        "candidate_index": j,
                        "seed": seed,
                        "best_index": result.best_index,
                        "identity_png": identity_name,
                        "best_png": best_name,
                        "noun_slots": job["noun_slots"],
                        "select_after": "noun_min_or_blip_post_download",
                        "not_equal_cat_blip": True,
                    }
                )
            except Exception as exc:
                failures.append(
                    {
                        "ok": False,
                        "multiseed": True,
                        "index": index,
                        "candidate_index": j,
                        "prompt_id": row["prompt_id"],
                        "seed": seed,
                        "error_type": type(exc).__name__,
                        "error": str(exc),
                        "traceback": traceback.format_exc()[-4000:],
                    }
                )
                print(
                    f"FAILED multiseed {row['prompt_id']} c{j}: {type(exc).__name__}: {exc}",
                    flush=True,
                )
                if isinstance(exc, (TimeoutError, torch.cuda.OutOfMemoryError)):
                    break
        write_json(
            out / "multiseed_candidates.json",
            {
                "schema": "gate-multiseed-candidates-v1",
                "k": ms_k,
                "required_noun_ids": list(REQUIRED_NOUN_IDS),
                "n_extra_ok": len(ms_candidates),
                "candidates": ms_candidates,
                "post_download": (
                    "Pick among baseline best + ms_* bests with noun-min CLIP or "
                    "BLIP slot-product (src/gate_post_joint_rerank.py / "
                    "src/blip_rerank_bon_candidates.py). Human Read required. "
                    "Not Equal-cat 0.6135."
                ),
                "not_equal_cat_blip": True,
            },
        )

    payload = plan_payload(True)
    payload["gpu_path_executed"] = True
    payload["n_ok"] = len(results)
    payload["n_failed"] = len(failures)
    payload["results"] = results
    payload["failures"] = failures
    payload["multiseed_k"] = ms_k
    payload["multiseed_extra_ok"] = len(ms_candidates)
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
