"""Manufactured CPU checks for the joint short screen. Not a BLIP score."""
from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from multireward_short_screen import build_report, run_structure_case, tpu_blockers  # noqa: E402


def test_joint_best_is_not_the_imagereward_best():
    case = run_structure_case()
    assert case["measured_sd_turbo"] is False
    assert case["mps_touched"] is False
    assert case["updates"] == 9
    assert case["joint_best_index"] != case["imagereward_best_index"]
    assert case["component_deltas"]["HPS"] < 0
    assert case["component_deltas"]["ImageReward"] > 0
    assert case["joint_best_weighted_reward_loss"] < case["identity_weighted_reward_loss"]
    assert case["visual_pass"] is None
    assert case["equal_cat_scored"] is False
    assert list(case["component_deltas"]) == ["HPS", "ImageReward", "CLIP", "PickScore"]


def test_tpu_hours_do_not_run_the_gate():
    report = tpu_blockers(ROOT)
    assert report["source_intact"] is True
    assert report["can_run_sd_turbo_gate"] is False
    assert report["pushed"] is False
    assert report["checked"]["metadata_tpu_off"] is True
    assert report["checked"]["upstream_adapter_requires_cuda"] is True


def test_report_does_not_claim_equal_cat(tmp_path):
    summary = {
        "reward": "ImageReward-only (ablation)",
        "results": [
            {"prompt_id": "shape_val:83", "text": "a round cookie and a square tin"},
        ],
    }
    summary_path = tmp_path / "summary.json"
    images = tmp_path / "images"
    images.mkdir()
    summary_path.write_text(json.dumps(summary))
    # No PNGs: the screen must record absence and still refuse BLIP.
    report = build_report(ROOT, summary_path, images)
    assert report["equal_cat_scored"] is False
    assert report["clears_random_0_6135"] is False
    assert report["gap_vs_random"] is None
    assert report["goal_complete"] is False
    assert report["v2_preflag"]["blip_allowed"] is False
    assert report["v2_preflag"]["rows"][0]["best"]["auto_flag"] == "image_absent"


def test_skip_path_has_no_v2_key():
    report = build_report(ROOT, None, None)
    assert "v2_preflag" not in report
    assert report["structure"]["indices_differ"] is True
