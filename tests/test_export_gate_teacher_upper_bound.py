"""Teacher-PNG export. No SD-Turbo and no Kaggle push."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import export_gate_teacher_upper_bound as exporter


def _pair(root: Path, folder: str, prompt_id: str, seed: str, prompt: str, png: bytes | None) -> None:
    path = root / "dataset" / "pairs" / folder
    path.mkdir(parents=True)
    timing = {
        "schema": "teacher-pair-timing-v1",
        "synthetic": False,
        "mode": "joint",
        "kind": "measured",
        "device": "cuda:0",
        "pair": {"prompt_id": prompt_id, "seed": seed, "prompt": prompt, "split": "validation"},
        "reward_weights": {"HPS": 5.0, "ImageReward": 1.0, "CLIP": 1.0, "PickScore": 0.05},
        "artifacts_sha256": {},
        "runtime": {"gpu_name": "Tesla T4"},
    }
    (path / "timing.json").write_text(json.dumps(timing))
    if png is not None:
        (path / "image.png").write_bytes(png)


def test_dedupe_keeps_one_png_and_records_missing_nouns(tmp_path):
    text = "a red bear and a brown book"
    _pair(tmp_path, "zz_long_copy_of_the_same_seed", "color_val:12", "111", text, b"png-a")
    _pair(tmp_path, "aa", "color_val:12", "111", text, b"png-a")
    _pair(tmp_path, "bb", "color_val:12", "222", text, None)
    _pair(tmp_path, "cc", "texture_val:999", "1", "not a gate prompt", b"nope")
    rows, scanned = exporter.find_gate_pairs(tmp_path)
    assert scanned == 4
    assert len(rows) == 3
    chosen = exporter.choose_copies(rows)
    assert [(row["prompt_id"], row["seed"], row["n_copies_on_disk"]) for row in chosen] == [
        ("color_val:12", "111", 2),
        ("color_val:12", "222", 1),
    ]
    assert chosen[0]["folder"].endswith("/aa")
    assert chosen[0]["image_present"] is True
    assert chosen[1]["image_present"] is False
    payload = exporter.export_pairs(tmp_path, tmp_path / "out")
    assert payload["sd_turbo_loaded"] is False
    assert payload["equal_cat_scored"] is False
    assert payload["clears_random_0_6135"] is False
    assert payload["visual_pass"] is None
    assert payload["n_exported_pngs"] == 1
    assert "color_val:136" in payload["missing_prompt_ids"]
    assert "shape_val:83" in payload["missing_prompt_ids"]
    assert "shape_val:181" in payload["missing_prompt_ids"]
    assert payload["noun_gate_present"] == []
    assert (tmp_path / "out" / "color_val_12__111.png").read_bytes() == b"png-a"
