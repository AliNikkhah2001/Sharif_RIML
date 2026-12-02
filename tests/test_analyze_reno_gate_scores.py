"""CPU noun preflags. No torch, no MPS, no Kaggle."""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import analyze_reno_gate_scores as preflag


def _split_brown_blue() -> np.ndarray:
    image = Image.new("RGB", (256, 256), (20, 40, 170))
    draw = ImageDraw.Draw(image)
    draw.rectangle([0, 0, 127, 255], fill=(120, 70, 40))
    return np.asarray(image)


def _nested_brown_in_blue() -> np.ndarray:
    image = Image.new("RGB", (256, 256), (20, 40, 170))
    draw = ImageDraw.Draw(image)
    draw.rectangle([96, 96, 160, 160], fill=(120, 70, 40))
    return np.asarray(image)


def _square_and_circle() -> np.ndarray:
    image = Image.new("RGB", (256, 256), (255, 255, 255))
    draw = ImageDraw.Draw(image)
    draw.rectangle([24, 48, 110, 134], fill=(30, 30, 30))
    draw.ellipse([140, 48, 230, 138], fill=(30, 30, 30))
    return np.asarray(image)


def _circle_only() -> np.ndarray:
    image = Image.new("RGB", (256, 256), (255, 255, 255))
    draw = ImageDraw.Draw(image)
    draw.ellipse([48, 48, 208, 208], fill=(30, 30, 30))
    return np.asarray(image)


def _two_peaks() -> np.ndarray:
    image = Image.new("RGB", (256, 256), (255, 255, 255))
    draw = ImageDraw.Draw(image)
    draw.polygon([(16, 230), (70, 36), (124, 230)], fill=(40, 40, 40))
    draw.polygon([(136, 230), (190, 70), (244, 230)], fill=(40, 40, 40))
    return np.asarray(image)


def _one_peak() -> np.ndarray:
    image = Image.new("RGB", (256, 256), (255, 255, 255))
    draw = ImageDraw.Draw(image)
    draw.polygon([(32, 230), (128, 28), (224, 230)], fill=(40, 40, 40))
    return np.asarray(image)


def test_split_colors_need_a_read_and_nested_colors_fail():
    split = preflag.preflag_rgb(_split_brown_blue(), "color_val:136")
    nested = preflag.preflag_rgb(_nested_brown_in_blue(), "color_val:136")
    assert split["auto_flag"] == "needs_read"
    assert split["visual_pass"] is None
    assert nested["auto_flag"] == "likely_fail"
    assert any(reason.startswith("nested_color:") for reason in nested["reasons"])


def _snowy_street() -> Image.Image:
    image = Image.new("RGB", (256, 256), (176, 182, 188))
    draw = ImageDraw.Draw(image)
    draw.rectangle([0, 140, 255, 255], fill=(188, 190, 194))
    return image


def _hanging_lanterns() -> np.ndarray:
    image = _snowy_street()
    draw = ImageDraw.Draw(image)
    draw.line([(0, 70), (255, 88)], fill=(50, 50, 54), width=2)
    for index, x in enumerate(range(8, 246, 22)):
        y = 36 + (index % 3) * 6
        draw.rectangle([x, y, x + 12, y + 28], fill=(245, 220, 40))
    return np.asarray(image)


def _dark_signal_heads() -> np.ndarray:
    image = _snowy_street()
    draw = ImageDraw.Draw(image)
    for x in (40, 120, 200):
        draw.rectangle([x, 36, x + 28, 128], fill=(18, 18, 22))
        draw.ellipse([x + 4, 44, x + 24, 64], fill=(40, 40, 44))
        draw.ellipse([x + 4, 70, x + 24, 90], fill=(240, 210, 40))
        draw.ellipse([x + 4, 96, x + 24, 116], fill=(40, 150, 40))
    return np.asarray(image)


def test_lantern_string_fails_and_dark_housings_still_need_a_read():
    lanterns = preflag.preflag_rgb(_hanging_lanterns(), "color_val:281")
    signals = preflag.preflag_rgb(_dark_signal_heads(), "color_val:281")
    assert lanterns["auto_flag"] == "likely_fail"
    assert "yellow_string_lanterns_not_stoplights" in lanterns["reasons"]
    assert "missing_color:snow" not in lanterns["reasons"]
    assert lanterns["visual_pass"] is None
    assert lanterns["detail"]["cannot_confirm_noun"] is True
    assert signals["auto_flag"] == "needs_read"
    assert signals["reasons"] == []
    assert signals["visual_pass"] is None
    assert signals["detail"]["stoplight_snow"]["pixels_cannot_confirm_stoplight"] is True


def test_read_stoplight_frames_are_lanterns_with_snow():
    root = Path(__file__).resolve().parents[1] / "artifacts/short_tto_mps_v3/images"
    for name in ("01_identity.png", "01_best.png"):
        flag = preflag.preflag_rgb(preflag.load_rgb(root / name), "color_val:281")
        assert flag["auto_flag"] == "likely_fail"
        assert flag["reasons"] == ["yellow_string_lanterns_not_stoplights"]
        assert flag["visual_pass"] is None
        assert flag["equal_cat_scored"] is False
        screen = flag["detail"]["stoplight_snow"]
        assert screen["fractions"]["snow"] >= preflag.MIN_COLOR_FRAC
        assert screen["lantern_components"] >= preflag.LANTERN_MIN_COUNT


def test_one_yellow_field_on_snow_is_not_a_lantern_string():
    image = _snowy_street()
    draw = ImageDraw.Draw(image)
    draw.rectangle([0, 0, 80, 255], fill=(240, 210, 40))
    flag = preflag.preflag_rgb(np.asarray(image), "color_val:281")
    assert flag["auto_flag"] == "needs_read"
    assert "yellow_string_lanterns_not_stoplights" not in flag["reasons"]


def _fused_pitcher_and_tan_book() -> np.ndarray:
    """Red pitcher with a gold window, and a tan book that passes as yellow."""
    image = Image.new("RGB", (256, 256), (130, 105, 50))
    draw = ImageDraw.Draw(image)
    draw.rectangle([96, 36, 160, 180], fill=(190, 45, 28))
    draw.rectangle([110, 40, 136, 170], fill=(158, 125, 32))
    draw.rectangle([36, 188, 214, 242], fill=(188, 160, 105))
    return np.asarray(image)


def _stacked_yellow_cap_on_red() -> np.ndarray:
    image = Image.new("RGB", (256, 256), (210, 205, 190))
    draw = ImageDraw.Draw(image)
    draw.rectangle([100, 36, 164, 107], fill=(230, 190, 35))
    draw.rectangle([100, 108, 164, 186], fill=(190, 40, 40))
    draw.rectangle([28, 196, 220, 242], fill=(230, 210, 165))
    return np.asarray(image)


def _split_yellow_book_red_vase() -> np.ndarray:
    image = Image.new("RGB", (256, 256), (130, 105, 50))
    draw = ImageDraw.Draw(image)
    draw.rectangle([24, 150, 120, 230], fill=(240, 210, 40))
    draw.rectangle([150, 40, 210, 170], fill=(190, 40, 40))
    return np.asarray(image)


def test_yellow_red_fusion_flags_one_vessel_and_split_colors_need_a_read():
    fused = preflag.preflag_rgb(_fused_pitcher_and_tan_book(), "color_val:134")
    stacked = preflag.preflag_rgb(_stacked_yellow_cap_on_red(), "color_val:134")
    split = preflag.preflag_rgb(_split_yellow_book_red_vase(), "color_val:134")
    assert fused["auto_flag"] == "likely_fail"
    assert "yellow_red_fused_on_one_vessel" in fused["reasons"]
    assert "cream_book_not_yellow" in fused["reasons"]
    assert fused["visual_pass"] is None
    assert fused["equal_cat_scored"] is False
    assert fused["detail"]["color_fusion"]["pixels_cannot_confirm_book_or_vase"] is True
    assert stacked["auto_flag"] == "likely_fail"
    assert stacked["reasons"] == ["yellow_red_fused_on_one_vessel"]
    assert stacked["detail"]["color_fusion"]["stacked_yellow_cap"] is True
    assert split["auto_flag"] == "needs_read"
    assert split["reasons"] == []
    assert split["visual_pass"] is None
    root = Path(__file__).resolve().parents[1] / "artifacts/short_tto_mps_v3/images"
    for name in ("04_identity.png", "04_best.png"):
        flag = preflag.preflag_rgb(preflag.load_rgb(root / name), "color_val:134")
        assert flag["auto_flag"] == "likely_fail"
        assert "yellow_red_fused_on_one_vessel" in flag["reasons"]
        assert "cream_book_not_yellow" in flag["reasons"]
        assert flag["visual_pass"] is None
        assert flag["equal_cat_scored"] is False
    assert preflag.preflag_rgb(_split_brown_blue(), "color_val:136")["auto_flag"] == "needs_read"
    assert preflag.preflag_rgb(_square_and_circle(), "shape_val:83")["auto_flag"] == "needs_read"
    assert preflag.preflag_rgb(_two_peaks(), "shape_val:181")["auto_flag"] == "needs_read"
    assert preflag.preflag_rgb(_one_peak(), "shape_val:181")["auto_flag"] == "likely_fail"


def test_missing_color_fails():
    blue = np.zeros((64, 64, 3), dtype=np.uint8)
    blue[:, :] = (20, 40, 170)
    flagged = preflag.preflag_rgb(blue, "color_val:136")
    assert flagged["auto_flag"] == "likely_fail"
    assert "missing_color:brown" in flagged["reasons"]


def test_square_edges_outrank_a_circle():
    square = preflag.axis_aligned_fraction(_square_and_circle())
    circle = preflag.axis_aligned_fraction(_circle_only())
    assert square > preflag.AXIS_ALIGNED_MIN
    assert circle < preflag.AXIS_ALIGNED_MIN
    assert preflag.preflag_rgb(_square_and_circle(), "shape_val:83")["auto_flag"] == "needs_read"
    assert preflag.preflag_rgb(_circle_only(), "shape_val:83")["auto_flag"] == "likely_fail"


def test_two_skyline_peaks_need_a_read_and_one_peak_fails():
    assert preflag.skyline_peak_count(_two_peaks()) >= 2
    assert preflag.skyline_peak_count(_one_peak()) < 2
    assert preflag.preflag_rgb(_two_peaks(), "shape_val:181")["auto_flag"] == "needs_read"
    assert preflag.preflag_rgb(_one_peak(), "shape_val:181")["auto_flag"] == "likely_fail"


def test_reward_drop_and_kernel_pass_do_not_unlock_blip(tmp_path):
    image_dir = tmp_path / "images"
    image_dir.mkdir()
    Image.fromarray(_split_brown_blue()).save(image_dir / "02_best.png")
    Image.fromarray(_square_and_circle()).save(image_dir / "07_best.png")
    Image.fromarray(_two_peaks()).save(image_dir / "05_best.png")
    scores = {
        "schema": preflag.SCORE_SCHEMA,
        "phase_a_passed": True,
        "equal_cat_scored": True,
        "results": [
            {
                "prompt_id": "color_val:136",
                "category": "color",
                "text": "a brown bird and a blue bear",
                "best_png": "02_best.png",
                "identity_weighted_reward_loss": 2.0,
                "best_weighted_reward_loss": 0.4,
            },
            {
                "prompt_id": "shape_val:83",
                "category": "shape",
                "text": "a round cookie and a square tin",
                "best_png": "07_best.png",
                "identity_weighted_reward_loss": 2.0,
                "best_weighted_reward_loss": 0.4,
            },
            {
                "prompt_id": "shape_val:181",
                "category": "shape",
                "text": "a pyramidal mountain and a conical volcano",
                "best_png": "05_best.png",
                "identity_weighted_reward_loss": 2.0,
                "best_weighted_reward_loss": 0.4,
            },
        ],
    }
    blocked = preflag.analyze(scores, image_dir)
    assert blocked["kernel_claimed_pass_ignored"] is True
    assert blocked["blip_allowed"] is False
    assert blocked["equal_cat_scored"] is False
    assert blocked["clears_random_0_6135"] is False
    assert blocked["rows"][0]["reward_dropped"] is True
    read = {prompt_id: True for prompt_id in preflag.REQUIRED_NOUN_IDS}
    opened = preflag.analyze(scores, image_dir, read_passes=read)
    assert opened["blip_allowed"] is True
    assert opened["equal_cat_scored"] is False
    assert opened["clears_random_0_6135"] is False


def test_predicted_miss_blocks_even_when_read_says_pass(tmp_path):
    image_dir = tmp_path / "images"
    image_dir.mkdir()
    Image.fromarray(np.full((64, 64, 3), (20, 40, 170), dtype=np.uint8)).save(image_dir / "bird.png")
    Image.fromarray(_square_and_circle()).save(image_dir / "tin.png")
    Image.fromarray(_two_peaks()).save(image_dir / "volcano.png")
    scores = {
        "schema": preflag.SCORE_SCHEMA,
        "phase_a_passed": None,
        "equal_cat_scored": False,
        "results": [
            {"prompt_id": "color_val:136", "category": "color", "text": "a brown bird and a blue bear", "best_png": "bird.png"},
            {"prompt_id": "shape_val:83", "category": "shape", "text": "a round cookie and a square tin", "best_png": "tin.png"},
            {"prompt_id": "shape_val:181", "category": "shape", "text": "a pyramidal mountain and a conical volcano", "best_png": "volcano.png"},
        ],
    }
    read = {prompt_id: True for prompt_id in preflag.REQUIRED_NOUN_IDS}
    report = preflag.analyze(scores, image_dir, read_passes=read)
    assert report["blip_allowed"] is False
    assert report["blip_reason"] == "heuristic_predicted_miss"
    overridden = preflag.analyze(scores, image_dir, read_passes=read, override_heuristic=True)
    assert overridden["blip_allowed"] is True
    assert overridden["equal_cat_scored"] is False


def test_absent_gate_images_block_blip():
    report = preflag.analyze(None, None)
    assert report["status"] == "gate_images_not_landed"
    assert report["n_rows"] == 15
    assert report["n_image_absent"] == 15
    assert report["blip_allowed"] is False
    assert report["gap_vs_random"] is None
    assert report["replaces_gate_prompts"] is False


def test_module_does_not_import_torch():
    text = Path(preflag.__file__).read_text()
    assert "import torch" not in text
    assert "to('mps')" not in text
    assert 'to("mps")' not in text


def test_joint_ir_divergence_flags_ir_only_not_saved(tmp_path):
    image_dir = tmp_path / "images"
    image_dir.mkdir()
    Image.fromarray(_split_brown_blue()).save(image_dir / "bird.png")
    trace = [
        {"weighted_reward_loss": 12.0, "losses": {"ImageReward": 2.0}},
        {"weighted_reward_loss": 2.0, "losses": {"ImageReward": 0.5}},
        {"weighted_reward_loss": 8.0, "losses": {"ImageReward": 4.0}},
    ]
    scores = {
        "schema": preflag.SCORE_SCHEMA,
        "results": [
            {
                "prompt_id": "color_val:136",
                "category": "color",
                "text": "a brown bird and a blue bear",
                "best_png": "bird.png",
                "best_index": 1,
                "joint_best_idx": 1,
                "ir_best_idx": 2,
                "identity_weighted_reward_loss": 12.0,
                "best_weighted_reward_loss": 2.0,
                "trace": trace,
                "selection": {"differs_from_imagereward_only": True},
            }
        ],
    }
    report = preflag.analyze(scores, image_dir)
    row = report["rows"][0]
    assert row["joint_ir_diverged"] is True
    assert row["ir_only_index_not_saved_png"] is True
    assert "ir_only_index_differs_joint_saved" in row["reasons"]
    assert "noun_gate_rejects_ir_only_winner" in row["reasons"]
    assert "color_val:136" in report["required_joint_ir_diverged_prompt_ids"]


def test_non_joint_saved_index_blocks_blip(tmp_path):
    image_dir = tmp_path / "images"
    image_dir.mkdir()
    Image.fromarray(_split_brown_blue()).save(image_dir / "bird.png")
    Image.fromarray(_square_and_circle()).save(image_dir / "tin.png")
    Image.fromarray(_two_peaks()).save(image_dir / "volcano.png")
    scores = {
        "schema": preflag.SCORE_SCHEMA,
        "results": [
            {
                "prompt_id": "color_val:136",
                "category": "color",
                "text": "a brown bird and a blue bear",
                "best_png": "bird.png",
                "best_index": 0,
                "joint_best_idx": 1,
                "ir_best_idx": 0,
            },
            {
                "prompt_id": "shape_val:83",
                "category": "shape",
                "text": "a round cookie and a square tin",
                "best_png": "tin.png",
                "best_index": 1,
                "joint_best_idx": 1,
                "ir_best_idx": 1,
            },
            {
                "prompt_id": "shape_val:181",
                "category": "shape",
                "text": "a pyramidal mountain and a conical volcano",
                "best_png": "volcano.png",
                "best_index": 1,
                "joint_best_idx": 1,
                "ir_best_idx": 1,
            },
        ],
    }
    read = {prompt_id: True for prompt_id in preflag.REQUIRED_NOUN_IDS}
    report = preflag.analyze(scores, image_dir, read_passes=read, override_heuristic=True)
    assert report["blip_allowed"] is False
    assert report["blip_reason"] == "kernel_saved_non_joint_latent"
    assert report["rows"][0]["auto_flag"] == "kernel_selection_error"


def test_labels_do_not_replace_official_text(tmp_path):
    image_dir = tmp_path / "images"
    image_dir.mkdir()
    Image.fromarray(_split_brown_blue()).save(image_dir / "bird.png")
    labels = {
        "items": [
            {
                "prompt_id": "color_val:136",
                "failure_modes": ["missing_bird", "bear_only"],
                "read_checklist": ["bird is distinct from the bear"],
                "negative_prompt": "no bird, only a bear",
                "binding_critique": "a bear can be drawn alone and the bird never appears",
            }
        ]
    }
    scores = {
        "schema": preflag.SCORE_SCHEMA,
        "results": [
            {
                "prompt_id": "color_val:136",
                "category": "color",
                "text": "a brown bird and a blue bear",
                "best_png": "bird.png",
            }
        ],
    }
    report = preflag.analyze(scores, image_dir, labels=labels)
    row = report["rows"][0]
    assert row["official_text"] == "a brown bird and a blue bear"
    assert row["replaces_official_prompt"] is False
    assert row["negative_prompt"] == "no bird, only a bear"
    assert row["label_source"] == "openrouter_failure_labels"
    assert row["critique_role"] == "post_hoc_metadata"
    assert row["binding_critique"] == "a bear can be drawn alone and the bird never appears"
    dumped = json.dumps(report)
    assert "a brown bird and a blue bear" in dumped
