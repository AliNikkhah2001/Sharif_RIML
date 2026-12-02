"""Pick one teacher latent per overlapping gate prompt and batch it to (1, 4, 64, 64).

teacher.npy on disk is float32 (4, 64, 64): 4 channels, not a batch of 4.
The joint trajectory rejects any batch size other than 1. Two seeds for the
same prompt are not stacked. Bird, square tin, and volcano stay torch.randn.

This module loads numpy only. It does not import torch, SD-Turbo, or diffusers.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

OVERLAP_IDS = ("color_val:12", "color_val:281", "shape_val:91", "texture_val:30")
NOUN_RANDN_IDS = ("color_val:136", "shape_val:83", "shape_val:181")
ON_DISK_SHAPE = (4, 64, 64)
BATCHED_SHAPE = (1, 4, 64, 64)
MANIFEST_NAME = "teacher_latents/manifest.json"
MAPPING_REL = "artifacts/gate_teacher_warmstart_2026-12-05/mapping.json"
PRIMARY_KERNEL_DIR = 'KERNEL_DIR = ROOT / "notebooks/kaggle_short_reno_gate"'
PRIMARY_RANDN = "torch.randn((1, 4, 64, 64), generator=generator, dtype=torch.float32)"


def bundled_name(prompt_id: str) -> str:
    return f"teacher_latents/{prompt_id.replace(':', '_')}.npy"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def choose_teacher_seed(seeds: list[dict]) -> tuple[dict, list[dict]]:
    """One seed. Highest best_index, then the smaller seed integer. Never a stack."""
    if not seeds:
        raise ValueError("overlapping prompt has no teacher seed")
    ordered = sorted(seeds, key=lambda item: (-int(item["best_index"]), int(item["seed"])))
    chosen = ordered[0]
    if chosen.get("warm_start_init") not in (None, "teacher.npy"):
        raise ValueError(f"warm start file must be teacher.npy, got {chosen.get('warm_start_init')}")
    return chosen, ordered[1:]


def batch_teacher_array(array: np.ndarray) -> np.ndarray:
    """(4, 64, 64) float32 -> (1, 4, 64, 64). The leading 1 is the batch.

    Axis 0 of the on-disk array is the 4 latent channels. Unsqueezing it would
    make a batch of 4 and is refused, as is a stack of two seeds (2, 4, 64, 64).
    """
    if not isinstance(array, np.ndarray):
        raise TypeError("teacher latent must be a numpy array")
    if array.dtype != np.float32:
        raise ValueError(f"teacher latent dtype {array.dtype}, expected float32")
    if array.shape != ON_DISK_SHAPE:
        raise ValueError(
            f"refusing teacher latent shape {tuple(array.shape)}; "
            "on disk is (4, 64, 64) and the trajectory batch is (1, 4, 64, 64). "
            "Do not stack seeds and do not treat the 4 channels as a batch."
        )
    batched = np.expand_dims(array, 0)
    if batched.shape != BATCHED_SHAPE:
        raise ValueError(f"batched shape {batched.shape}")
    if int(batched.shape[0]) != 1 or tuple(batched.shape[1:]) != ON_DISK_SHAPE:
        raise ValueError("batch axis is not a leading 1 in front of (4, 64, 64)")
    if not np.isfinite(batched).all():
        raise ValueError("teacher latent is not finite")
    return np.ascontiguousarray(batched)


def _randn_row(*, index: int, prompt_id: str, schedule_seed: int, reason: str) -> dict:
    return {
        "index": index,
        "prompt_id": prompt_id,
        "z0_init": "torch.randn",
        "reason": reason,
        "schedule_seed": schedule_seed,
        "schedule_seed_draws_z0": True,
        "teacher_seed": None,
        "teacher_best_index": None,
        "teacher_sha256": None,
        "bundled_file": None,
        "source_teacher_npy": None,
        "on_disk_shape": None,
        "batched_shape": list(BATCHED_SHAPE),
        "dtype": None,
        "cuda_dtype": "float16",
        "unused_teacher_seeds": [],
        "initial_npy_used": False,
        "noun_gate_prompt": prompt_id in NOUN_RANDN_IDS,
        "noun_gate_left_randn": prompt_id in NOUN_RANDN_IDS,
    }


def _teacher_row(*, index: int, prompt_id: str, schedule_seed: int, chosen: dict, unused: list[dict]) -> dict:
    return {
        "index": index,
        "prompt_id": prompt_id,
        "z0_init": "teacher.npy",
        "reason": "overlapping_prompt_one_teacher_latent",
        "schedule_seed": schedule_seed,
        "schedule_seed_draws_z0": False,
        "teacher_seed": str(chosen["seed"]),
        "teacher_best_index": int(chosen["best_index"]),
        "teacher_sha256": chosen["teacher_sha256"],
        "bundled_file": bundled_name(prompt_id),
        "source_teacher_npy": chosen["teacher_npy"],
        "on_disk_shape": list(ON_DISK_SHAPE),
        "batched_shape": list(BATCHED_SHAPE),
        "dtype": "float32",
        "cuda_dtype": "float16",
        "unused_teacher_seeds": [
            {"seed": str(item["seed"]), "best_index": int(item["best_index"]), "reason": "batch_is_1"}
            for item in unused
        ],
        "initial_npy_used": False,
        "noun_gate_prompt": False,
        "noun_gate_left_randn": False,
        "selection_rule": "highest best_index, then smaller seed integer; one latent, not a stack",
    }


def rows_from_mapping(mapping: dict, prompts: list[dict], seed_for) -> list[dict]:
    if tuple(mapping.get("present_prompt_ids") or ()) != OVERLAP_IDS:
        raise ValueError(f"present prompts drifted from {list(OVERLAP_IDS)}")
    if tuple(mapping.get("noun_gate_prompt_ids") or ()) != NOUN_RANDN_IDS:
        raise ValueError("noun-gate ids drifted")
    if mapping.get("noun_gate_with_latent") not in ([], None):
        raise ValueError("noun-gate prompts must not have a teacher latent")
    if mapping.get("warm_start", {}).get("init_file") != "teacher.npy":
        raise ValueError("mapping warm start is not teacher.npy")
    if mapping.get("warm_start", {}).get("initial_npy_is_the_warm_start") is not False:
        raise ValueError("initial.npy must not be the warm start")
    by_id = {item["prompt_id"]: item for item in mapping["prompts"]}
    if set(by_id) != set(OVERLAP_IDS):
        raise ValueError("mapping prompt records do not match the four overlapping ids")
    rows = []
    for index, prompt in enumerate(prompts):
        prompt_id = prompt["prompt_id"]
        schedule_seed = seed_for(index)
        if prompt_id in NOUN_RANDN_IDS:
            if prompt_id in by_id:
                raise ValueError(f"{prompt_id} is bird, tin, or volcano and must stay randn")
            rows.append(_randn_row(
                index=index, prompt_id=prompt_id, schedule_seed=schedule_seed, reason="noun_gate_no_teacher",
            ))
            continue
        if prompt_id not in by_id:
            rows.append(_randn_row(
                index=index, prompt_id=prompt_id, schedule_seed=schedule_seed, reason="no_landed_teacher",
            ))
            continue
        chosen, unused = choose_teacher_seed(by_id[prompt_id]["seeds"])
        rows.append(_teacher_row(
            index=index,
            prompt_id=prompt_id,
            schedule_seed=schedule_seed,
            chosen=chosen,
            unused=unused,
        ))
    _assert_row_contract(rows, prompts)
    return rows


def rows_from_manifest(manifest: dict, prompts: list[dict], seed_for) -> list[dict]:
    """Kaggle has the bundled manifest, not the repo mapping."""
    if manifest.get("init_file") != "teacher.npy":
        raise ValueError("manifest init file is not teacher.npy")
    if tuple(manifest.get("noun_prompt_ids_randn") or ()) != NOUN_RANDN_IDS:
        raise ValueError("manifest noun list drifted")
    by_id = {item["prompt_id"]: item for item in manifest["prompts"]}
    if set(by_id) != set(OVERLAP_IDS):
        raise ValueError("manifest must name exactly the four overlapping prompts")
    rows = []
    for index, prompt in enumerate(prompts):
        prompt_id = prompt["prompt_id"]
        schedule_seed = seed_for(index)
        if prompt_id in NOUN_RANDN_IDS:
            rows.append(_randn_row(
                index=index, prompt_id=prompt_id, schedule_seed=schedule_seed, reason="noun_gate_no_teacher",
            ))
            continue
        item = by_id.get(prompt_id)
        if item is None:
            rows.append(_randn_row(
                index=index, prompt_id=prompt_id, schedule_seed=schedule_seed, reason="no_landed_teacher",
            ))
            continue
        chosen = {
            "seed": item["seed"],
            "best_index": item["best_index"],
            "teacher_sha256": item["sha256"],
            "teacher_npy": item["source_teacher_npy"],
            "warm_start_init": "teacher.npy",
        }
        unused = [
            {"seed": extra["seed"], "best_index": extra["best_index"]}
            for extra in item.get("unused_teacher_seeds") or []
        ]
        rows.append(_teacher_row(
            index=index, prompt_id=prompt_id, schedule_seed=schedule_seed, chosen=chosen, unused=unused,
        ))
    _assert_row_contract(rows, prompts)
    return rows


def _assert_row_contract(rows: list[dict], prompts: list[dict]) -> None:
    if [row["prompt_id"] for row in rows] != [prompt["prompt_id"] for prompt in prompts]:
        raise ValueError("init rows drifted from the gate prompt order")
    teachers = [row["prompt_id"] for row in rows if row["z0_init"] == "teacher.npy"]
    if tuple(teachers) != OVERLAP_IDS:
        raise ValueError(f"teacher inits {teachers} != {list(OVERLAP_IDS)}")
    for row in rows:
        if row["batched_shape"] != list(BATCHED_SHAPE):
            raise ValueError(f"{row['prompt_id']} batched shape drifted")
        if row["prompt_id"] in NOUN_RANDN_IDS:
            if row["z0_init"] != "torch.randn" or row["teacher_seed"] is not None or row["noun_gate_left_randn"] is not True:
                raise ValueError(f"{row['prompt_id']} must stay randn with no teacher")
        elif row["z0_init"] == "teacher.npy":
            if row["schedule_seed_draws_z0"] is not False or row["initial_npy_used"] is not False:
                raise ValueError(f"{row['prompt_id']} schedule seed or initial.npy leaked into z0")
            if row["on_disk_shape"] != list(ON_DISK_SHAPE):
                raise ValueError(f"{row['prompt_id']} on-disk shape drifted")
            if len(row["unused_teacher_seeds"]) > 0 and row["batched_shape"][0] != 1:
                raise ValueError(f"{row['prompt_id']} unused seeds were batched in")
        elif row["z0_init"] != "torch.randn" or row["teacher_seed"] is not None:
            raise ValueError(f"{row['prompt_id']} init is neither teacher.npy nor randn")


def manifest_from_rows(rows: list[dict]) -> dict:
    prompts = []
    for row in rows:
        if row["z0_init"] != "teacher.npy":
            continue
        prompts.append({
            "prompt_id": row["prompt_id"],
            "seed": row["teacher_seed"],
            "best_index": row["teacher_best_index"],
            "sha256": row["teacher_sha256"],
            "file": row["bundled_file"],
            "source_teacher_npy": row["source_teacher_npy"],
            "on_disk_shape": list(ON_DISK_SHAPE),
            "batched_shape": list(BATCHED_SHAPE),
            "unused_teacher_seeds": row["unused_teacher_seeds"],
        })
    return {
        "schema": "short-reno-gate-warmstart-latents-v1",
        "init_file": "teacher.npy",
        "not_initial_npy": True,
        "on_disk_shape": list(ON_DISK_SHAPE),
        "batched_shape": list(BATCHED_SHAPE),
        "batch_rule": "np.expand_dims(array, 0) on float32 (4, 64, 64); exactly one seed; noun prompts omitted",
        "selection_rule": "highest best_index, then smaller seed integer; never stack seeds",
        "noun_prompt_ids_randn": list(NOUN_RANDN_IDS),
        "replaces_primary_autopush": False,
        "prompts": prompts,
    }


def assert_manifest_matches(rows: list[dict], manifest: dict) -> None:
    from_manifest_ids = [item["prompt_id"] for item in manifest["prompts"]]
    teacher_ids = [row["prompt_id"] for row in rows if row["z0_init"] == "teacher.npy"]
    if from_manifest_ids != teacher_ids:
        raise ValueError("bundled manifest prompt set drifted from the mapping selection")
    by_id = {item["prompt_id"]: item for item in manifest["prompts"]}
    for row in rows:
        if row["z0_init"] != "teacher.npy":
            if row["prompt_id"] in by_id:
                raise ValueError(f"manifest includes randn prompt {row['prompt_id']}")
            continue
        item = by_id[row["prompt_id"]]
        if item["seed"] != row["teacher_seed"] or item["sha256"] != row["teacher_sha256"]:
            raise ValueError(f"{row['prompt_id']} manifest seed or hash drifted")
        if item["file"] != row["bundled_file"]:
            raise ValueError(f"{row['prompt_id']} bundled path drifted")
        if item.get("unused_teacher_seeds") != row["unused_teacher_seeds"]:
            raise ValueError(f"{row['prompt_id']} unused seeds drifted")


def load_checked_array(path: Path, expected_sha: str) -> np.ndarray:
    if path.is_symlink() or not path.is_file():
        raise FileNotFoundError(f"missing teacher latent {path}")
    digest = sha256_file(path)
    if digest != expected_sha:
        raise ValueError(f"sha256 mismatch for {path.name}: {digest} != {expected_sha}")
    array = np.load(path, allow_pickle=False)
    return array


def verify_table(rows: list[dict], notebook_dir: Path, repo: Path | None) -> list[dict]:
    """Load each bundled teacher.npy, check the hash, and unsqueeze to batch 1."""
    checked = []
    for row in rows:
        if row["z0_init"] != "teacher.npy":
            checked.append({**row, "array_checked": False})
            continue
        path = notebook_dir / row["bundled_file"]
        array = load_checked_array(path, row["teacher_sha256"])
        batched = batch_teacher_array(array)
        source_matches = None
        if repo is not None and row["source_teacher_npy"]:
            source = repo / row["source_teacher_npy"]
            if source.is_file():
                source_digest = sha256_file(source)
                if source_digest != row["teacher_sha256"]:
                    raise ValueError(f"{row['prompt_id']} bundled file does not match the mapped teacher.npy")
                source_matches = True
        checked.append({
            **row,
            "array_checked": True,
            "source_sha_matches": source_matches,
            "batched_shape": [int(dim) for dim in batched.shape],
            "on_disk_shape": [int(dim) for dim in array.shape],
        })
    return checked


def load_mapping(repo: Path) -> dict | None:
    path = repo / MAPPING_REL
    if not path.is_file():
        return None
    return json.loads(path.read_text())


def load_manifest(notebook_dir: Path) -> dict:
    path = notebook_dir / MANIFEST_NAME
    if not path.is_file():
        raise FileNotFoundError(f"missing {path}")
    return json.loads(path.read_text())


def build_and_verify(prompts: list[dict], seed_for, notebook_dir: Path, repo: Path) -> list[dict]:
    manifest = load_manifest(notebook_dir)
    mapping = load_mapping(repo)
    if mapping is None:
        rows = rows_from_manifest(manifest, prompts, seed_for)
    else:
        rows = rows_from_mapping(mapping, prompts, seed_for)
        assert_manifest_matches(rows, manifest)
    checked = verify_table(rows, notebook_dir, repo if mapping is not None else repo)
    _assert_row_contract(checked, prompts)
    return checked


def assert_primary_autopush_untouched(repo: Path) -> None:
    """The Dec 5 watcher must keep pushing the from-scratch gate."""
    push = repo / "src" / "push_reno_gate_when_quota.py"
    entry = repo / "notebooks" / "kaggle_short_reno_gate" / "short_reno_gate_entry.py"
    if not push.is_file() or not entry.is_file():
        return
    push_text = push.read_text()
    entry_text = entry.read_text()
    if PRIMARY_KERNEL_DIR not in push_text:
        raise ValueError("primary autopush target changed")
    if "kaggle_short_reno_gate_warmstart" in push_text:
        raise ValueError("primary autopush must not reference the warmstart kernel")
    if "teacher.npy" in push_text:
        raise ValueError("primary autopush must not read teacher.npy")
    if PRIMARY_RANDN not in entry_text:
        raise ValueError("primary gate no longer draws randn")
    if "teacher.npy" in entry_text or "warmstart" in entry_text:
        raise ValueError("primary gate entry absorbed the warm-start")


def copy_selected_latents(repo: Path, notebook_dir: Path, prompts: list[dict], seed_for) -> dict:
    """Write the four chosen teacher.npy files and manifest.json. Local only."""
    mapping = load_mapping(repo)
    if mapping is None:
        raise FileNotFoundError(MAPPING_REL)
    rows = rows_from_mapping(mapping, prompts, seed_for)
    manifest = manifest_from_rows(rows)
    latent_dir = notebook_dir / "teacher_latents"
    latent_dir.mkdir(parents=True, exist_ok=True)
    for row in rows:
        if row["z0_init"] != "teacher.npy":
            continue
        source = repo / row["source_teacher_npy"]
        array = load_checked_array(source, row["teacher_sha256"])
        batched = batch_teacher_array(array)
        if batched.shape != BATCHED_SHAPE:
            raise RuntimeError(row["prompt_id"])
        dest = notebook_dir / row["bundled_file"]
        np.save(dest, np.ascontiguousarray(array))
        if sha256_file(dest) != row["teacher_sha256"]:
            raise RuntimeError(f"copy changed the hash of {dest.name}")
    (notebook_dir / MANIFEST_NAME).write_text(json.dumps(manifest, indent=2) + "\n")
    assert_manifest_matches(rows, manifest)
    return manifest
