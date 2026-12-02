"""Status print. No Kaggle calls and no MPS."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import riml_goal_status as status


def test_dead_watchers_are_restartable_and_v3_is_not():
    processes = [
        (3931, "python -u src/short_tto_mps_experiment.py --n-prompts 12 --steps 8 --seed 2 --out artifacts/short_tto_mps_v3"),
        (4029, "python -u src/amortize_tto_targets.py --watch-dir artifacts/short_tto_mps_v3/images --out artifacts/amortize_tto_v3"),
    ]
    rows = {row["role"]: row for row in status.match_roles(processes)}
    assert rows["v3"]["alive"] is True
    assert rows["v3"]["restartable"] is False
    assert rows["v3_amortize"]["alive"] is True
    assert rows["union_amortize"]["restartable"] is True
    assert rows["gate_autopush"]["restartable"] is True
    assert rows["resume_autopush"]["restartable"] is True


def test_pair_count_ignores_partials(tmp_path):
    images = tmp_path / "images"
    images.mkdir()
    (images / "00_latents.pt").write_bytes(b"a")
    (images / "01_latents.partial.pt").write_bytes(b"b")
    (images / "00_best.png").write_bytes(b"c")
    counted = status.count_v3(images, tmp_path / "summary.json", tmp_path / "union.json")
    assert counted["finished_latents"] == 1
    assert counted["partial_files"] == 1
    assert counted["summary"] is False
    assert counted["finished_run"] is False


def test_quota_parser_refuses_a_push_command():
    def runner(command):
        assert command[-1] == "quota"
        assert "push" not in command
        text = "GPU 32.95h 0.00h 30.00h 2026-12-05T00:00:00\nTPU 0.00h 20.00h 20.00h 2026-12-05T00:00:00\n"
        return 0, text

    parsed = status.poll_quota("primary", runner=runner)
    assert parsed["gpu_remaining"] == "0.00h"
    assert parsed["push_allowed"] is False
    assert parsed["reason"] == "gpu_remaining_is_0"


def test_render_keeps_the_goal_open(tmp_path, monkeypatch):
    monkeypatch.setattr(status, "LIVE_PATH", tmp_path / "missing.json")
    monkeypatch.setattr(status, "V3_DIR", tmp_path / "v3")
    monkeypatch.setattr(status, "UNION_SUMMARY", tmp_path / "union.json")
    report = status.collect(
        poll=False,
        processes=[
            (1, "python src/short_tto_mps_experiment.py --n-prompts 12 --steps 8 --seed 2 --out artifacts/short_tto_mps_v3"),
        ],
    )
    text = status.render(report)
    assert "goal_complete=false" in text
    assert "clears_random_0_6135=false" in text
    assert "finished_latents=0/12" in text
    assert "enable_tpu=False" in text
    assert "machine_shape=NvidiaTeslaT4" in text
    assert "--print-score-command" in text
    assert "kernels push" not in text


def test_live_gate_metadata_is_still_t4_tpu_off():
    meta = status.gate_metadata()
    assert meta["ok"] is True
    assert meta["enable_tpu"] is False
    assert meta["machine_shape"] == "NvidiaTeslaT4"
    assert meta["dataset_sources_empty"] is True
    assert meta["texture_mounts_match"] is True
    blob = json.dumps(meta)
    assert "NvidiaTeslaT4" in blob
