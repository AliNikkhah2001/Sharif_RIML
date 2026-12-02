"""Optional warm-start gate. No SD-Turbo and no kernel push."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks" / "kaggle_short_reno_gate_warmstart"
sys.path.insert(0, str(NOTEBOOK))

import short_reno_gate_warmstart_entry as entry  # noqa: E402
import warmstart_init as ws  # noqa: E402


def test_unsqueeze_keeps_channels_behind_a_batch_of_one():
    array = np.zeros((4, 64, 64), dtype=np.float32)
    array[3, 10, 20] = np.float32(1.25)
    batched = ws.batch_teacher_array(array)
    assert batched.shape == (1, 4, 64, 64)
    assert batched.shape[0] == 1
    assert tuple(batched.shape[1:]) == (4, 64, 64)
    assert batched[0, 3, 10, 20] == np.float32(1.25)


def test_refuses_stacked_seeds_and_a_channel_sized_batch():
    stacked = np.zeros((2, 4, 64, 64), dtype=np.float32)
    with pytest.raises(ValueError, match="refusing"):
        ws.batch_teacher_array(stacked)
    channels_as_batch = np.zeros((4, 1, 64, 64), dtype=np.float32)
    with pytest.raises(ValueError, match="refusing"):
        ws.batch_teacher_array(channels_as_batch)


def test_color_val_12_keeps_the_later_teacher_and_does_not_stack():
    mapping = json.loads((ROOT / ws.MAPPING_REL).read_text())
    bear = next(item for item in mapping["prompts"] if item["prompt_id"] == "color_val:12")
    chosen, unused = ws.choose_teacher_seed(bear["seeds"])
    assert chosen["seed"] == "9261708279818731131"
    assert int(chosen["best_index"]) == 48
    assert [item["seed"] for item in unused] == ["821832794046793267"]
    assert len(unused) == 1


def test_noun_prompts_stay_randn_when_a_teacher_is_injected():
    mapping = json.loads((ROOT / ws.MAPPING_REL).read_text())
    poisoned = json.loads(json.dumps(mapping))
    poisoned["noun_gate_with_latent"] = ["color_val:136"]
    with pytest.raises(ValueError, match="noun-gate"):
        ws.rows_from_mapping(poisoned, list(entry.GATE_PROMPTS), entry.seed_for)
    rows = ws.rows_from_mapping(mapping, list(entry.GATE_PROMPTS), entry.seed_for)
    by_id = {row["prompt_id"]: row for row in rows}
    for prompt_id in ("color_val:136", "shape_val:83", "shape_val:181"):
        assert by_id[prompt_id]["z0_init"] == "torch.randn"
        assert by_id[prompt_id]["teacher_seed"] is None
        assert by_id[prompt_id]["noun_gate_left_randn"] is True
        assert by_id[prompt_id]["bundled_file"] is None
    for prompt_id in ws.OVERLAP_IDS:
        assert by_id[prompt_id]["z0_init"] == "teacher.npy"
        assert by_id[prompt_id]["batched_shape"] == [1, 4, 64, 64]
        assert by_id[prompt_id]["schedule_seed_draws_z0"] is False
        assert by_id[prompt_id]["initial_npy_used"] is False
    assert by_id["color_val:134"]["z0_init"] == "torch.randn"


def test_primary_autopush_still_targets_the_from_scratch_gate():
    ws.assert_primary_autopush_untouched(ROOT)
    push = (ROOT / "src" / "push_reno_gate_when_quota.py").read_text()
    primary = (ROOT / "notebooks" / "kaggle_short_reno_gate" / "short_reno_gate_entry.py").read_text()
    assert 'KERNEL_DIR = ROOT / "notebooks/kaggle_short_reno_gate"' in push
    assert "kaggle_short_reno_gate_warmstart" not in push
    assert "teacher.npy" not in primary
    assert "warmstart" not in primary
    assert ws.PRIMARY_RANDN in primary


def test_bundled_latents_match_the_mapping_and_batch_to_one():
    rows = ws.build_and_verify(
        prompts=list(entry.GATE_PROMPTS),
        seed_for=entry.seed_for,
        notebook_dir=NOTEBOOK,
        repo=ROOT,
    )
    teachers = [row for row in rows if row["z0_init"] == "teacher.npy"]
    assert [row["prompt_id"] for row in teachers] == list(ws.OVERLAP_IDS)
    assert all(row["array_checked"] is True and row["source_sha_matches"] is True for row in teachers)
    assert all(row["batched_shape"] == [1, 4, 64, 64] for row in teachers)
    bear = next(row for row in teachers if row["prompt_id"] == "color_val:12")
    assert bear["unused_teacher_seeds"][0]["seed"] == "821832794046793267"
    assert bear["batched_shape"][0] == 1


def test_cpu_dry_run_plan_marks_the_fallback_and_does_not_score(tmp_path, monkeypatch):
    monkeypatch.setattr(entry, "output_dir", lambda: tmp_path)
    entry._PLANNED = None
    path = entry.write_plan(False)
    payload = json.loads(path.read_text())
    assert payload["schema"] == "short-reno-gate-warmstart-plan-v1"
    assert payload["status"] == "cpu_dry_run"
    assert payload["cuda"] is False
    assert payload["gpu_path_executed"] is False
    assert payload["n_points"] == 50
    assert payload["updates"] == 49
    assert payload["mode"] == "joint"
    assert payload["replaces_primary_autopush"] is False
    assert payload["manual_push_only"] is True
    assert payload["primary_kernel_path"] == "notebooks/kaggle_short_reno_gate"
    assert payload["kernel_id"] == "alinikkhah2001/reno-short-multireward-gate-warmstart-v1"
    assert payload["warm_start_prompt_ids"] == list(ws.OVERLAP_IDS)
    assert payload["noun_gate_left_randn"] == list(ws.NOUN_RANDN_IDS)
    assert payload["clears_random_0_6135"] is False
    assert payload["equal_cat_scored"] is False
    assert payload["phase_a_passed"] is None
    by_id = {row["prompt_id"]: row for row in payload["z0_init"]}
    assert by_id["color_val:136"]["z0_init"] == "torch.randn"
    assert by_id["shape_val:83"]["z0_init"] == "torch.randn"
    assert by_id["shape_val:181"]["z0_init"] == "torch.randn"
    assert by_id["color_val:281"]["z0_init"] == "teacher.npy"
    assert by_id["color_val:281"]["teacher_seed"] == "4893686914086676541"
    assert by_id["color_val:12"]["teacher_best_index"] == 48
    assert "kaggle_short_reno_gate_warmstart" in payload["push_command"]
    assert payload["push_command"].count("kaggle_short_reno_gate_warmstart") == 1
    selection = json.loads((tmp_path / "selection_check.json").read_text())
    assert selection["measured_sd_turbo"] is False
    assert selection["mps_touched"] is False
    assert selection["visual_pass"] is None
