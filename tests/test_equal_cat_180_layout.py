"""CPU layout checks for the 180-image follow-on. No SD-Turbo and no BLIP score."""
import json
import subprocess
import sys
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
ENTRY = ROOT / "notebooks" / "kaggle_equal_cat_180" / "equal_cat_180_entry.py"
sys.path.insert(0, str(ENTRY.parent))

import equal_cat_180_entry as job  # noqa: E402


def test_budget_fits_weekly_30h():
    block = job.budget_block()
    assert block["weekly_gpu_hours"] == 30.0
    assert block["excludes_model_load"] is True
    assert block["excludes_blip_vqa"] is True
    assert block["phase_a_15_gpu_hours"] == {"p50": 0.301, "p90": 0.310, "max": 0.335}
    assert block["follow_on_180_gpu_hours"] == {"p50": 3.606, "p90": 3.714, "max": 4.015}
    assert block["phase_a_plus_180_gpu_hours"] == {"p50": 3.907, "p90": 4.024, "max": 4.349}
    assert block["headroom_hours_after_phase_a_plus_180"]["max"] == 25.651
    assert block["percent_of_weekly_30h"]["p50"] == 13.0
    assert block["percent_of_weekly_30h"]["max"] == 14.5
    assert block["phase_a_plus_180_gpu_hours"]["max"] < 30.0


def test_layout_is_180_adapter_records():
    records = job.layout_records()
    assert len(records) == 180
    assert {row["category"] for row in records} == {"color", "shape", "texture"}
    assert all(sum(1 for row in records if row["category"] == name) == 60 for name in ("color", "shape", "texture"))
    assert all(row["n_points"] == 50 and row["updates"] == 49 and row["mode"] == "joint" for row in records)
    assert all(row["method"] == "reno_joint_50" for row in records)
    assert len({(row["prompt_id"], row["seed"]) for row in records}) == 180
    assert len({row["image_id"] for row in records}) == 180
    assert all(row["phase_a_seed"] != int(row["seed"]) for row in records)
    by_cat = {}
    for row in records:
        by_cat.setdefault(row["category"], []).append(row["question_id"])
    for ids in by_cat.values():
        assert ids == list(range(60))


def test_noun_gate_rejects_a_reward_delta_and_an_equal_cat_claim(tmp_path):
    missing = job.noun_gate_decision(tmp_path / "absent.json")
    assert missing["allow_cuda"] is False
    reward = tmp_path / "reward.json"
    reward.write_text(
        json.dumps(
            {
                "schema": "noun-gate-pass-v1",
                "phase_a_passed": True,
                "equal_cat_scored": True,
                "clears_random_0_6135": True,
                "reward_delta_is_not_a_pass": False,
                "reads": {"color_val:136": "loss dropped"},
            }
        )
    )
    assert job.noun_gate_decision(reward)["allow_cuda"] is False


def test_stage_blip_matches_prepare_run_names(tmp_path):
    records = job.layout_records()
    image_root = tmp_path / "images_root"
    for row in records:
        path = image_root / row["relative_png"]
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (8, 8), (20, 40, 60)).save(path)
    staged = job.stage_blip(image_root, tmp_path / "staged", job.SOURCE_ROOT)
    assert staged["ran_vqa"] is False
    assert staged["clears_random_0_6135"] is False
    assert len(staged["prepare_run_dirs"]) == 3
    for directory in staged["prepare_run_dirs"]:
        samples = list((Path(directory) / "samples").glob("*.png"))
        assert len(samples) == 60
    color_dir = Path(staged["prepare_run_dirs"][0])
    first = next(row for row in records if row["category"] == "color" and row["question_id"] == 0)
    assert (color_dir / "samples" / first["prepare_run_filename"]).is_file()


def test_cpu_dry_run_does_not_import_torch():
    proc = subprocess.run(
        [sys.executable, str(ENTRY)],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "cpu_dry_run_stop_before_model_download" in proc.stdout
    line = next(line for line in proc.stdout.splitlines() if line.startswith("{"))
    payload = json.loads(line)
    assert payload["status"] == "cpu_dry_run"
    assert payload["torch_imported"] is False
    assert payload["gpu_path_executed"] is False
    assert payload["n_points"] == 50
    assert payload["clears_random_0_6135"] is False
    plan = json.loads((ROOT / "artifacts" / "kaggle_equal_cat_180_dryrun" / "plan.json").read_text())
    assert plan["n_images"] == 180
    assert plan["generate_now"] is False
    assert plan["autopush"] is False
    assert plan["budget"]["follow_on_180_gpu_hours"]["max"] == 4.015
