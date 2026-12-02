"""CPU checks that the gate saves the joint latent, not the ImageReward latent.

Manufactured tensors only. Not a BLIP score and not an image result.
"""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "notebooks" / "kaggle_short_reno_gate"))

import short_reno_gate_entry as gate  # noqa: E402
from multireward_short_screen import run_structure_case  # noqa: E402


def test_manufactured_joint_selection_diverges_from_imagereward():
    check = gate.manufactured_selection_check()
    screen = run_structure_case()
    assert check["measured_sd_turbo"] is False
    assert check["mps_touched"] is False
    assert check["gpu_path_executed"] is False
    assert check["equal_cat_scored"] is False
    assert check["visual_pass"] is None
    assert check["joint_best_index"] == 28
    assert check["joint_best_index"] > 9
    assert check["imagereward_only_best_index"] == 0
    assert check["indices_differ"] is True
    assert check["joint_best_index"] == screen["joint_best_index"]
    assert check["imagereward_only_best_index"] == screen["imagereward_best_index"]
    assert check["component_deltas_at_joint_best"]["HPS"] < 0
    assert check["component_deltas_at_joint_best"]["ImageReward"] > 0
    assert check["selection"]["formula"] == "HPS*5 + ImageReward*1 + CLIP*1 + PickScore*0.05"
    assert gate.gate_digest() == gate.GATE_DIGEST


def test_ir_index_is_rejected_as_the_saved_latent():
    trace = [
        {
            "losses": {"HPS": 2.0, "ImageReward": 0.1, "CLIP": 0.1, "PickScore": 0.1},
            "weighted_reward_loss": 10.0,
        },
        {
            "losses": {"HPS": 0.1, "ImageReward": 3.0, "CLIP": 0.1, "PickScore": 0.1},
            "weighted_reward_loss": 1.0,
        },
    ]
    with pytest.raises(ValueError, match="not the joint"):
        gate.selection_record(trace, 0)
    record = gate.selection_record(trace, 1)
    assert record["selected_index"] == 1
    assert record["imagereward_only_best_index"] == 0
    assert record["joint_best_idx"] == 1
    assert record["ir_best_idx"] == 0
    assert record["differs_from_imagereward_only"] is True
    assert record["regularizer_excluded"] is True
    assert record["weights"]["HPS"] == 5.0
    assert record["weights"]["ImageReward"] == 1.0
    assert record["weights"]["CLIP"] == 1.0
    assert record["weights"]["PickScore"] == 0.05


def test_every_score_row_logs_joint_and_ir_indices():
    names = [name for name, _ in gate.REWARD_WEIGHTS]
    differ = [
        {"losses": {name: 2.0 for name in names}, "weighted_reward_loss": 12.0},
        {"losses": {"HPS": 0.2, "ImageReward": 4.0, "CLIP": 0.2, "PickScore": 0.2}, "weighted_reward_loss": 2.0},
    ]
    same = [
        {"losses": {name: 1.0 for name in names}, "weighted_reward_loss": 8.0},
        {"losses": {name: 0.4 for name in names}, "weighted_reward_loss": 3.0},
    ]
    rows = []
    for index, (prompt, trace, best) in enumerate(
        ((gate.GATE_PROMPTS[0], differ, 1), (gate.GATE_PROMPTS[1], same, 1))
    ):
        rows.append(
            gate.score_row(
                index=index,
                row=prompt,
                seed=gate.seed_for(index),
                best_index=best,
                updates=1,
                trace=trace,
                identity_name=f"{index:02d}_identity.png",
                best_name=f"{index:02d}_best.png",
            )
        )
    envelope = gate.score_envelope(rows, [], status="index_log_check")
    gate.assert_score_envelope(envelope)
    assert rows[0]["joint_best_idx"] == 1
    assert rows[0]["ir_best_idx"] == 0
    assert rows[0]["joint_best_idx"] != rows[0]["ir_best_idx"]
    assert rows[1]["joint_best_idx"] == rows[1]["ir_best_idx"] == 1
    assert envelope["results"][1]["selection"]["ir_best_idx"] == 1
    assert envelope["equal_cat_scored"] is False


def test_critique_metadata_does_not_replace_prompts():
    before = [dict(row) for row in gate.GATE_PROMPTS]
    critique = gate.post_hoc_critique()
    assert critique["attached"] is True
    assert critique["replaces_gate_prompts"] is False
    assert critique["used_as_generation_prompt"] is False
    assert critique["n"] == 15
    assert list(gate.GATE_PROMPTS) == before
    assert gate.gate_digest() == gate.GATE_DIGEST
    by_id = {row["prompt_id"]: row for row in critique["items"]}
    assert "missing_bird" in by_id["color_val:136"]["failure_modes"]
    for row in gate.GATE_PROMPTS:
        item = by_id[row["prompt_id"]]
        assert item["replaces_official_prompt"] is False
        assert item["binding_critique"] != row["text"]
        assert row["text"] not in item["binding_critique"]


def test_missing_labels_stay_unattached(tmp_path):
    critique = gate.post_hoc_critique(tmp_path / "missing.json")
    assert critique["attached"] is False
    assert critique["replaces_gate_prompts"] is False
    assert critique["n"] == 0
