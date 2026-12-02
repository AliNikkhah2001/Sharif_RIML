"""Optional teacher warm-start map. No SD-Turbo and no kernel push."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import export_gate_teacher_warmstart as warm


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _pair(
    root: Path,
    folder: str,
    prompt_id: str,
    seed: str,
    prompt: str,
    *,
    initial: np.ndarray | None,
    teacher: np.ndarray | None,
    teacher_hash: str | None = None,
    image: bool = True,
    best_index: int | None = 46,
    synthetic: bool = False,
) -> None:
    path = root / "dataset" / "pairs" / folder
    path.mkdir(parents=True)
    hashes = {}
    if initial is not None:
        np.save(path / "initial.npy", initial)
        hashes["initial"] = _digest(path / "initial.npy")
    if teacher is not None:
        np.save(path / "teacher.npy", teacher)
        hashes["teacher"] = teacher_hash if teacher_hash is not None else _digest(path / "teacher.npy")
    if image:
        (path / "image.png").write_bytes(b"png")
    timing = {
        "schema": "teacher-pair-timing-v1",
        "synthetic": synthetic,
        "mode": "joint",
        "kind": "measured",
        "device": "cuda:0",
        "pair": {"prompt_id": prompt_id, "seed": seed, "prompt": prompt, "split": "validation"},
        "reward_weights": {"HPS": 5.0, "ImageReward": 1.0, "CLIP": 1.0, "PickScore": 0.05},
        "artifacts_sha256": hashes,
        "runtime": {"gpu_name": "Tesla T4"},
    }
    (path / "timing.json").write_text(json.dumps(timing))
    if best_index is not None:
        (path / "record.json").write_text(json.dumps({
            "payload": {"teacher": {"best_index": best_index, "updates": 49}},
        }))


def _latent(mark: float) -> np.ndarray:
    arr = np.zeros((4, 64, 64), dtype=np.float32)
    arr[0, 0, 0] = mark
    return arr


def test_maps_only_hash_matched_teacher_latents_and_leaves_noun_gate_absent(tmp_path: Path):
    bear = "a red bear and a brown book"
    lights = "Many stoplights flash yellow on a snow covered street."
    good_initial = _latent(1.0)
    good_teacher = _latent(2.0)
    _pair(tmp_path, "zz_long_missing_teacher", "color_val:12", "111", bear, initial=good_initial, teacher=None)
    _pair(tmp_path, "aa", "color_val:12", "111", bear, initial=good_initial, teacher=good_teacher, best_index=46)
    _pair(
        tmp_path, "bad_hash", "color_val:12", "222", bear,
        initial=good_initial, teacher=good_teacher, teacher_hash="0" * 64, best_index=48,
    )
    _pair(
        tmp_path, "bad_shape", "color_val:281", "333", lights,
        initial=good_initial, teacher=np.zeros((4, 8, 8), dtype=np.float32), best_index=43,
    )
    _pair(tmp_path, "lights", "color_val:281", "444", lights, initial=good_initial, teacher=good_teacher, image=False, best_index=43)
    _pair(tmp_path, "not_gate", "texture_val:999", "1", "not a gate prompt", initial=good_initial, teacher=good_teacher)

    rows, scanned = warm.find_gate_pairs(tmp_path)
    assert scanned == 6
    status = {
        "kernel_path": "notebooks/kaggle_short_reno_gate",
        "init": "torch.randn",
        "n_points": 50,
        "updates": 49,
        "uses_warm_start_mapping": False,
        "unchanged": True,
    }
    payload = warm.build_mapping(rows, scanned, tmp_path, status)
    assert payload["sd_turbo_loaded"] is False
    assert payload["decoded_latents"] is False
    assert payload["equal_cat_scored"] is False
    assert payload["clears_random_0_6135"] is False
    assert payload["visual_pass"] is None
    assert payload["primary_autopush"]["uses_warm_start_mapping"] is False
    assert payload["warm_start"]["init_file"] == "teacher.npy"
    assert payload["warm_start"]["initial_npy_is_the_warm_start"] is False
    assert payload["present_prompt_ids"] == ["color_val:12", "color_val:281"]
    assert payload["n_seeds"] == 2
    assert "color_val:136" in payload["absent_prompt_ids"]
    assert "shape_val:83" in payload["absent_prompt_ids"]
    assert "shape_val:181" in payload["absent_prompt_ids"]
    assert payload["noun_gate_with_latent"] == []

    bear_row = payload["prompts"][0]
    assert bear_row["text"] == bear
    assert len(bear_row["seeds"]) == 1
    seed = bear_row["seeds"][0]
    assert seed["seed"] == "111"
    assert seed["folder"].endswith("/aa")
    assert seed["teacher_npy"].endswith("/aa/teacher.npy")
    assert seed["warm_start_init"] == "teacher.npy"
    assert seed["best_index"] == 46
    assert seed["shape"] == [4, 64, 64]
    assert seed["n_copies_on_disk"] == 2
    assert seed["skipped_copies"][0]["reason"] == "missing"
    assert all(item["seed"] != "222" for item in bear_row["seeds"])
    rejected = {(item["prompt_id"], item["seed"]): item["copies"] for item in payload["rejected_seeds"]}
    assert rejected[("color_val:12", "222")][0]["reason"] == "sha256_mismatch"
    assert rejected[("color_val:281", "333")][0]["reason"] == "shape_or_dtype"

    lights_row = payload["prompts"][1]
    assert lights_row["seeds"][0]["seed"] == "444"
    assert lights_row["seeds"][0]["image_present"] is False
    assert lights_row["seeds"][0]["teacher_npy"].endswith("/lights/teacher.npy")


def test_primary_gate_source_stays_from_scratch():
    status = warm.primary_gate_status(warm.ROOT)
    assert status["unchanged"] is True
    assert status["init"] == "torch.randn"
    assert status["n_points"] == 50
    assert status["uses_warm_start_mapping"] is False
    entry = (warm.ROOT / "notebooks/kaggle_short_reno_gate/short_reno_gate_entry.py").read_text()
    push = (warm.ROOT / "src/push_reno_gate_when_quota.py").read_text()
    assert warm.RANDN_LINE in entry
    assert "teacher.npy" not in entry
    assert "notebooks/kaggle_short_reno_gate" in push
    assert '"kernels", "push"' in push
