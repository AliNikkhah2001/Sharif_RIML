"""CPU mandatory-Read flags from gate scores. No torch, no MPS."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import gate_missing_noun_risk as risk


def test_phase_a_noun_gate_always_mandatory():
    row = {
        "prompt_id": "color_val:136",
        "joint_best_idx": 10,
        "ir_best_idx": 10,
        "ir_start": -1.0,
        "ir_best": -0.5,
    }
    out = risk.assess_row(row, "a brown bird and a blue bear")
    assert out["mandatory_read"] is True
    assert "phase_a_noun_gate" in out["reasons"]


def test_joint_ir_divergence_flags_read():
    row = {
        "prompt_id": "color_val:12",
        "joint_best_idx": 28,
        "ir_best_idx": 0,
        "ir_start": 1.0,
        "ir_best": 1.2,
    }
    out = risk.assess_row(row, "a red bear and a brown book")
    assert out["mandatory_read"] is True
    assert "joint_ir_diverged_saved_not_ir_argmin" in out["reasons"]


def test_visual_pass_clears_mandatory():
    row = {
        "prompt_id": "color_val:136",
        "visual_pass": True,
        "joint_best_idx": 1,
        "ir_best_idx": 1,
    }
    out = risk.assess_row(row, "a brown bird and a blue bear")
    assert out["mandatory_read"] is False


def test_build_report_counts_mandatory(tmp_path):
    scores = [
        {"prompt_id": "color_val:136", "joint_best_idx": 1, "ir_best_idx": 1},
        {"prompt_id": "color_val:12", "joint_best_idx": 2, "ir_best_idx": 2},
    ]
    path = tmp_path / "scores.json"
    path.write_text(json.dumps(scores))
    report = risk.build_report(risk.load_scores(path))
    assert report["n_mandatory_read"] >= 1
    assert "color_val:136" in report["mandatory_prompt_ids"]


def test_extract_noun_phrases_pair():
    phrases = risk.extract_counted_noun_phrases("a round cookie and a square tin")
    assert "round cookie" in phrases
    assert "square tin" in phrases