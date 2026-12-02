"""Side-by-side teacher vs short-gate copies. No SD-Turbo and no generation."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "notebooks" / "kaggle_short_reno_gate"))

import export_gate_teacher_vs_short_gate as exporter
import short_reno_gate_entry as gate


def _teacher(root: Path, prompt_id: str, seed: str, png: bytes) -> None:
    name = f"{prompt_id.replace(':', '_')}__{seed}.png"
    (root / name).write_bytes(png)


def _inventory(root: Path, pairs: list[dict]) -> None:
    payload = {
        "schema": "gate-teacher-upper-bound-v1",
        "present_prompt_ids": sorted({row["prompt_id"] for row in pairs}),
        "pairs": pairs,
    }
    (root / "inventory.json").write_text(json.dumps(payload))


def _scores(gate_dir: Path, rows: list[dict], n_points: int = 50) -> None:
    gate_dir.mkdir(parents=True)
    (gate_dir / "images").mkdir()
    (gate_dir / "plan.json").write_text(json.dumps({
        "n_points": n_points,
        "updates": n_points - 1,
        "gate_prompts": list(gate.GATE_PROMPTS),
    }))
    (gate_dir / "scores.json").write_text(json.dumps({
        "schema": gate.SCORE_SCHEMA,
        "equal_cat_scored": False,
        "clears_random_0_6135": False,
        "phase_a_passed": None,
        "results": rows,
    }))


def test_copies_landed_teachers_beside_gate_best_and_skips_the_rest(tmp_path: Path):
    teacher = tmp_path / "teacher"
    teacher.mkdir()
    _teacher(teacher, "color_val:12", "111", b"teacher-a")
    _teacher(teacher, "color_val:12", "222", b"teacher-b")
    _teacher(teacher, "color_val:281", "333", b"teacher-c")
    _inventory(teacher, [
        {
            "prompt_id": "color_val:12",
            "text": "a red bear and a brown book",
            "seed": "111",
            "export_png": "color_val_12__111.png",
            "image_sha256": None,
            "trace": {"best_index": 46, "updates": 49, "n_points": 50},
        },
        {
            "prompt_id": "color_val:12",
            "text": "a red bear and a brown book",
            "seed": "222",
            "export_png": "color_val_12__222.png",
            "trace": {"best_index": 48, "updates": 49, "n_points": 50},
        },
        {
            "prompt_id": "color_val:281",
            "text": "Many stoplights flash yellow on a snow covered street.",
            "seed": "333",
            "export_png": "color_val_281__333.png",
            "trace": {"best_index": 43, "updates": 49, "n_points": 50},
        },
    ])
    gate_dir = tmp_path / "gate"
    _scores(gate_dir, [
        {
            "ok": True,
            "index": 0,
            "prompt_id": "color_val:12",
            "text": "a red bear and a brown book",
            "seed": 1,
            "updates": 49,
            "best_index": 40,
            "best_png": "00_best.png",
        },
        {
            "ok": True,
            "index": 4,
            "prompt_id": "color_val:281",
            "text": "Many stoplights flash yellow on a snow covered street.",
            "seed": 69,
            "updates": 9,
            "best_index": 9,
            "best_png": "04_best.png",
        },
        {
            "ok": True,
            "index": 2,
            "prompt_id": "color_val:136",
            "text": "a brown bird and a blue bear",
            "seed": 35,
            "updates": 49,
            "best_index": 20,
            "best_png": "02_best.png",
        },
    ])
    (gate_dir / "images" / "00_best.png").write_bytes(b"gate-bear")
    (gate_dir / "images" / "04_best.png").write_bytes(b"gate-lights")
    (gate_dir / "images" / "02_best.png").write_bytes(b"gate-bird")
    before = [dict(row) for row in gate.GATE_PROMPTS]
    out = tmp_path / "compare"
    payload = exporter.export_compare(gate_dir, teacher, out)
    assert [dict(row) for row in gate.GATE_PROMPTS] == before
    assert len(gate.GATE_PROMPTS) == 15
    assert payload["sd_turbo_loaded"] is False
    assert payload["generated"] is False
    assert payload["prompts_changed"] is False
    assert payload["visual_pass"] is None
    assert payload["equal_cat_scored"] is False
    assert payload["clears_random_0_6135"] is False
    assert payload["noun_gate_in_compare"] == []
    assert payload["n_copied_prompts"] == 1
    assert payload["n_teacher_pngs"] == 2
    assert [row["prompt_id"] for row in payload["missing_gate_best"]] == ["color_val:281"]
    assert payload["missing_gate_best"][0]["reason"] == "updates_not_49"
    bear = out / "color_val_12"
    assert (bear / "gate_best.png").read_bytes() == b"gate-bear"
    assert (bear / "teacher__111.png").read_bytes() == b"teacher-a"
    assert (bear / "teacher__222.png").read_bytes() == b"teacher-b"
    assert not (out / "color_val_281").exists()
    assert not (out / "color_val_136").exists()
    assert "color_val:136" not in {row["prompt_id"] for row in payload["copied"]}


def test_ten_point_plan_copies_nothing(tmp_path: Path):
    teacher = tmp_path / "teacher"
    teacher.mkdir()
    _teacher(teacher, "texture_val:30", "9", b"jar")
    _inventory(teacher, [{
        "prompt_id": "texture_val:30",
        "text": "a plastic container and a glass jar",
        "seed": "9",
        "export_png": "texture_val_30__9.png",
        "trace": {"best_index": 48, "updates": 49, "n_points": 50},
    }])
    gate_dir = tmp_path / "gate"
    _scores(gate_dir, [{
        "ok": True,
        "index": 13,
        "prompt_id": "texture_val:30",
        "text": "a plastic container and a glass jar",
        "seed": 222,
        "updates": 49,
        "best_index": 48,
        "best_png": "13_best.png",
    }], n_points=10)
    (gate_dir / "images" / "13_best.png").write_bytes(b"gate-jar")
    payload = exporter.export_compare(gate_dir, teacher, tmp_path / "compare")
    assert payload["status"] == "refused_not_50_point"
    assert payload["n_copied_prompts"] == 0
    assert not (tmp_path / "compare").exists()


def test_waiting_plan_names_the_four_landed_teachers_and_copies_nothing():
    teacher = Path(__file__).resolve().parents[1] / "artifacts" / "gate_teacher_upper_bound_2026-12-01"
    plan = exporter.waiting_plan(teacher)
    assert plan["status"] == "waiting_for_gate_download"
    assert plan["compare_prompt_ids"] == [
        "color_val:12",
        "color_val:281",
        "shape_val:91",
        "texture_val:30",
    ]
    assert plan["official_prompt_count"] == 15
    assert set(plan["noun_gate_prompt_ids"]).isdisjoint(plan["compare_prompt_ids"])
    names = {row["prompt_id"]: row["gate_best_png"] for row in plan["expected"]}
    assert names["color_val:12"] == "images/00_best.png"
    assert names["color_val:281"] == "images/04_best.png"
    assert names["shape_val:91"] == "images/08_best.png"
    assert names["texture_val:30"] == "images/13_best.png"
    assert plan["generated"] is False
    assert not (teacher.parent / "gate_teacher_vs_short_gate_2026-12-05").exists()
