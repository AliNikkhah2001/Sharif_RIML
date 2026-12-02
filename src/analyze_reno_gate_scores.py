#!/usr/bin/env python3
"""CPU preflag for a downloaded ReNO gate ``scores.json`` and its PNGs.

This does not load SD-Turbo, CLIP, or BLIP, and it does not touch MPS.
Pixel checks can flag a missing color, a nested color, yellow and red fused
on one vessel (a tan book counted as yellow), a missing square, or a single
skyline peak. They cannot see a bird, a tin, or a volcano, so they never set
``visual_pass`` and they never clear 0.6135.

When ``scores.json`` is present, each row also records ``joint_best_idx`` vs
``ir_best_idx``. A divergence means the saved PNG is not the ImageReward-only
frame; that is intentional. ``best_index`` must equal ``joint_best_idx`` or
``blip_allowed`` stays false.

``blip_allowed`` stays false until the three required PNGs exist and a Read
sidecar marks every one true. A heuristic ``likely_fail`` still blocks that
step unless ``--override-heuristic`` is passed. Equal-cat stays unscored.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "notebooks" / "kaggle_short_reno_gate"))

from short_reno_gate_entry import (  # noqa: E402
    ATTRIBUTE_SLOTS,
    GATE_DIGEST,
    GATE_PROMPTS,
    REQUIRED_NOUN_IDS,
    SCORE_SCHEMA,
    gate_digest,
)

SCHEMA = "gate-noun-preflag-v1"
RANDOM_EQUAL_CAT = 0.6135
TEACHER_EQUAL_CAT = 0.7427
MIN_COLOR_FRAC = 0.012
NESTED_FRAC = 0.72
# Fit on synthetic PIL drawings in tests/test_analyze_reno_gate_scores.py.
# A filled square is near 1. A filled circle lands near 0.45.
AXIS_ALIGNED_MIN = 0.62
MIN_STRONG_EDGES = 30
PEAK_MIN_HEIGHT_FRAC = 0.12
PEAK_SEPARATION_FRAC = 0.18
COLOR_PAIRS = {
    "color_val:12": ("red", "brown"),
    "color_val:134": ("yellow", "red"),
    "color_val:136": ("brown", "blue"),
    "color_val:193": ("yellow", "green"),
}
# color_val:281 snow is overcast gray, not RGB>200 white. Fit on the 2026-12-01
# Read of artifacts/short_tto_mps_v3/images/01_identity.png and 01_best.png:
# street luma sits near 179, strict white is ~0.002, lower-half snow is ~0.28.
SNOW_LUMA_MIN = 165
SNOW_CHROMA_MAX = 45
# Lantern string vs dark signal housing, same Read. On the 256px thumbnail both
# frames have 18–19 yellow boxes spread across ~0.77 of the width. About 13 of
# those have a dark ring under 0.25 (no signal housing). Distant boxes sit near
# wires, so their own ring is darker and the bright-only span is only ~0.45.
# The street-wide span is what matches the hanging string. A yellow disk in a
# black housing has a dark ring near 1 and does not count. This is not a pass.
LANTERN_MIN_AREA = 12
LANTERN_MAX_AREA = 900
LANTERN_MIN_COUNT = 8
LANTERN_MAX_DARK_RING = 0.25
LANTERN_MIN_XSPAN = 0.60
LANTERN_MAX_CENTER_Y = 0.70
DARK_LUMA_MAX = 90
# color_val:134 Read, 2026-12-01, 04_identity.png and 04_best.png at 256px.
# Where the red pitcher fill is at least 0.55, warm gold still covers about
# 0.25 of those rows on the identity frame and about 0.32 on the best frame.
# The largest strict-yellow blob is the open book, mean near (158, 125, 71),
# so those pixels are tan rather than a yellow book. A solid red vase on the
# same olive wall stays near 0.13 gold, under the 0.20 bar. A yellow cap that
# shares the red body's width and touches it is the same fusion. Not a pass.
FUSION_BODY_RED_ROW = 0.55
FUSION_BODY_GOLD_MIN = 0.20
FUSION_MIN_BODY_ROW_FRAC = 0.12
FUSION_MIN_RED_AREA_FRAC = 0.03
FUSION_STACK_X_OVERLAP = 0.75
FUSION_STACK_MAX_GAP = 2
FUSION_MIN_COMPONENT_FRAC = 0.02
CREAM_BLUE_MIN = 55.0
CREAM_GREEN_LAG = 25.0
CREAM_GREEN_MAX = 170.0
README_CHECKS = {
    "color_val:136": (
        "a bird is visible and is not the blue bear",
        "brown stays on the bird and blue stays on the bear",
    ),
    "shape_val:83": (
        "a square tin with flat sides is visible",
        "the tin is not the round cookie",
    ),
    "shape_val:181": (
        "a conical volcano is its own object",
        "the volcano is not fused into the pyramidal mountain",
    ),
}


def _write(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=True) + "\n")
    tmp.replace(path)


def load_rgb(path: Path, max_side: int = 256) -> np.ndarray:
    image = Image.open(path).convert("RGB")
    image.thumbnail((max_side, max_side), Image.Resampling.BOX)
    return np.asarray(image)


def color_masks(rgb: np.ndarray) -> dict[str, np.ndarray]:
    red_ch = rgb[:, :, 0].astype(np.int16)
    green_ch = rgb[:, :, 1].astype(np.int16)
    blue_ch = rgb[:, :, 2].astype(np.int16)
    red = (red_ch > 150) & (red_ch > green_ch + 40) & (red_ch > blue_ch + 40)
    yellow = (red_ch > 170) & (green_ch > 140) & (blue_ch < 130) & ((red_ch + green_ch) > (blue_ch * 3))
    green = (green_ch > 80) & (green_ch > red_ch + 15) & (green_ch > blue_ch + 10) & ~yellow
    blue = (blue_ch > 90) & (blue_ch > red_ch + 25) & (blue_ch > green_ch + 10)
    white = (red_ch > 200) & (green_ch > 200) & (blue_ch > 200)
    brown = (
        (red_ch > 70) & (red_ch < 190) & (green_ch > 35) & (green_ch < 140) & (blue_ch < 110)
        & (red_ch > green_ch + 8) & (green_ch >= blue_ch) & ~red & ~yellow
    )
    return {
        "red": red,
        "yellow": yellow,
        "green": green,
        "blue": blue,
        "white": white,
        "brown": brown,
    }


def _fraction_inside(inner: np.ndarray, outer: np.ndarray) -> float:
    if int(inner.sum()) < 10 or int(outer.sum()) < 10:
        return 0.0
    ys, xs = np.nonzero(outer)
    x0, x1 = int(xs.min()), int(xs.max())
    y0, y1 = int(ys.min()), int(ys.max())
    iys, ixs = np.nonzero(inner)
    inside = (ixs >= x0) & (ixs <= x1) & (iys >= y0) & (iys <= y1)
    return float(inside.mean())


def color_binding_flags(rgb: np.ndarray, first: str, second: str) -> dict:
    masks = color_masks(rgb)
    total = float(rgb.shape[0] * rgb.shape[1])
    fracs = {name: float(masks[name].sum()) / total for name in (first, second)}
    reasons = []
    for name in (first, second):
        if fracs[name] < MIN_COLOR_FRAC:
            reasons.append(f"missing_color:{name}")
    nested = {
        f"{first}_inside_{second}": _fraction_inside(masks[first], masks[second]),
        f"{second}_inside_{first}": _fraction_inside(masks[second], masks[first]),
    }
    if not any(item.startswith("missing_color:") for item in reasons):
        for key, value in nested.items():
            if value >= NESTED_FRAC:
                reasons.append(f"nested_color:{key}")
    return {
        "fractions": fracs,
        "nested": nested,
        "reasons": reasons,
        "likely_fail": bool(reasons),
    }


def _vessel_gold_mask(rgb: np.ndarray) -> np.ndarray:
    """Warm gold that the red mask missed. Olive walls match this too."""
    red_ch = rgb[:, :, 0].astype(np.int16)
    green_ch = rgb[:, :, 1].astype(np.int16)
    blue_ch = rgb[:, :, 2].astype(np.int16)
    red = color_masks(rgb)["red"]
    return (red_ch > 115) & (green_ch > 70) & (blue_ch < 80) & (green_ch > blue_ch + 20) & ~red


def _tan_page(mean: np.ndarray) -> bool:
    red, green, blue = float(mean[0]), float(mean[1]), float(mean[2])
    return blue >= CREAM_BLUE_MIN and green <= red - CREAM_GREEN_LAG and green < CREAM_GREEN_MAX


def yellow_red_vessel_fusion(rgb: np.ndarray) -> dict:
    """Flag yellow-book / red-vase prompts when the colors share one vessel.

    A reason is a screen before Read. It does not show that a book or a vase
    is present, and it does not set ``visual_pass``.
    """
    height, width = rgb.shape[:2]
    total = float(height * width)
    red = color_masks(rgb)["red"]
    yellow = color_masks(rgb)["yellow"]
    gold = _vessel_gold_mask(rgb)
    red_boxes = _component_boxes(red)
    yellow_boxes = _component_boxes(yellow)
    reasons: list[str] = []
    body_gold_frac = 0.0
    body_row_frac = 0.0
    red_area_frac = 0.0
    stacked = False
    yellow_mean = None
    cream = False
    red_box = None
    if red_boxes:
        area, y0, y1, x0, x1 = max(red_boxes)
        red_box = (area, y0, y1, x0, x1)
        red_area_frac = area / total
        row_red = red[:, x0 : x1 + 1].mean(axis=1)
        body = row_red >= FUSION_BODY_RED_ROW
        body_row_frac = float(body.mean())
        if body.any():
            body_gold_frac = float(gold[body, x0 : x1 + 1].mean())
        mixed = (
            red_area_frac >= FUSION_MIN_RED_AREA_FRAC
            and body_row_frac >= FUSION_MIN_BODY_ROW_FRAC
            and body_gold_frac >= FUSION_BODY_GOLD_MIN
        )
        if mixed:
            reasons.append("yellow_red_fused_on_one_vessel")
    if yellow_boxes and red_box is not None:
        yellow_box = max(yellow_boxes)
        _, yy0, yy1, yx0, yx1 = yellow_box
        _, ry0, ry1, rx0, rx1 = red_box
        overlap = max(0, min(yx1, rx1) - max(yx0, rx0) + 1)
        width_ref = max(1, min(yx1 - yx0 + 1, rx1 - rx0 + 1))
        if yy1 < ry0:
            gap = ry0 - yy1 - 1
        elif ry1 < yy0:
            gap = yy0 - ry1 - 1
        else:
            gap = 0
        y_center = (yy0 + yy1) / 2.0
        r_center = (ry0 + ry1) / 2.0
        mean = rgb[yy0 : yy1 + 1, yx0 : yx1 + 1].astype(np.float32).mean(axis=(0, 1))
        yellow_mean = [round(float(mean[0]), 1), round(float(mean[1]), 1), round(float(mean[2]), 1)]
        cream = _tan_page(mean) and y_center > r_center
        stacked = (
            yellow_box[0] / total >= FUSION_MIN_COMPONENT_FRAC
            and red_area_frac >= FUSION_MIN_RED_AREA_FRAC
            and overlap / width_ref >= FUSION_STACK_X_OVERLAP
            and gap <= FUSION_STACK_MAX_GAP
            and y_center < r_center
        )
        if stacked and "yellow_red_fused_on_one_vessel" not in reasons:
            reasons.append("yellow_red_fused_on_one_vessel")
    if reasons and cream:
        reasons.append("cream_book_not_yellow")
    return {
        "body_gold_frac": body_gold_frac,
        "body_row_frac": body_row_frac,
        "red_area_frac": red_area_frac,
        "stacked_yellow_cap": stacked,
        "cream_book": bool(reasons and cream),
        "largest_yellow_mean_rgb": yellow_mean,
        "reasons": list(reasons),
        "pixels_cannot_confirm_book_or_vase": True,
    }


def axis_aligned_fraction(rgb: np.ndarray) -> float:
    gray = rgb.astype(np.float32).mean(axis=2)
    gx = np.zeros_like(gray)
    gy = np.zeros_like(gray)
    gx[:, 1:-1] = gray[:, 2:] - gray[:, :-2]
    gy[1:-1, :] = gray[2:, :] - gray[:-2, :]
    mag = np.hypot(gx, gy)
    strong = mag > 40.0
    count = int(strong.sum())
    if count < MIN_STRONG_EDGES:
        return 0.0
    angle = np.abs(np.degrees(np.arctan2(gy, gx)))
    near = np.minimum(angle, 180.0 - angle)
    axis = (near < 20.0) | (np.abs(near - 90.0) < 20.0)
    return float(np.logical_and(axis, strong).sum() / count)


def skyline_peak_count(rgb: np.ndarray) -> int:
    gray = rgb.astype(np.float32).mean(axis=2)
    height, width = gray.shape
    skyline = np.zeros(width, dtype=np.float32)
    for column in range(width):
        dark = np.nonzero(gray[:, column] < 180.0)[0]
        if len(dark):
            skyline[column] = float(height - int(dark[0]))
    kernel = max(3, width // 40)
    smooth = np.convolve(skyline, np.ones(kernel, dtype=np.float32) / kernel, mode="same")
    separation = max(3, int(width * PEAK_SEPARATION_FRAC))
    floor = PEAK_MIN_HEIGHT_FRAC * height
    peaks: list[int] = []
    for index in range(separation, width - separation):
        window = smooth[index - separation : index + separation + 1]
        if smooth[index] < floor or smooth[index] < float(window.max()):
            continue
        if peaks and index - peaks[-1] < separation:
            continue
        peaks.append(index)
    return len(peaks)


def snow_street_mask(rgb: np.ndarray) -> np.ndarray:
    """Bright low-chroma pixels in the lower half. Sky gray is not the street."""
    values = rgb.astype(np.int16)
    luma = values.mean(axis=2)
    chroma = values.max(axis=2) - values.min(axis=2)
    snow = (luma >= SNOW_LUMA_MIN) & (chroma <= SNOW_CHROMA_MAX)
    street = np.zeros(snow.shape, dtype=bool)
    street[snow.shape[0] // 2 :] = snow[snow.shape[0] // 2 :]
    return street


def _component_boxes(mask: np.ndarray) -> list[tuple[int, int, int, int, int]]:
    """4-connected boxes as (area, y0, y1, x0, x1) with inclusive edges."""
    height, width = mask.shape
    labels = np.zeros((height, width), dtype=np.int32)
    parent = [0]

    def find(node: int) -> int:
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    def union(left: int, right: int) -> None:
        root_left, root_right = find(left), find(right)
        if root_left != root_right:
            parent[root_right] = root_left

    count = 0
    for y in range(height):
        row = mask[y]
        for x in range(width):
            if not row[x]:
                continue
            west = int(labels[y, x - 1]) if x else 0
            north = int(labels[y - 1, x]) if y else 0
            if west and north:
                labels[y, x] = west
                if west != north:
                    union(west, north)
            elif west or north:
                labels[y, x] = west or north
            else:
                count += 1
                parent.append(count)
                labels[y, x] = count
    if count == 0:
        return []
    boxes: dict[int, list[int]] = {}
    for y in range(height):
        for x in range(width):
            label = int(labels[y, x])
            if not label:
                continue
            root = find(label)
            box = boxes.get(root)
            if box is None:
                boxes[root] = [1, y, y, x, x]
            else:
                box[0] += 1
                if y < box[1]:
                    box[1] = y
                elif y > box[2]:
                    box[2] = y
                if x < box[3]:
                    box[3] = x
                elif x > box[4]:
                    box[4] = x
    return [(box[0], box[1], box[2], box[3], box[4]) for box in boxes.values()]


def _dark_ring_fraction(rgb: np.ndarray, yellow: np.ndarray, box: tuple[int, int, int, int, int]) -> float:
    """Share of the 2px ring around a yellow box that is dark and not yellow."""
    _, y0, y1, x0, x1 = box
    height, width = yellow.shape
    pad = 2
    y_start, x_start = max(0, y0 - pad), max(0, x0 - pad)
    y_stop, x_stop = min(height, y1 + 1 + pad), min(width, x1 + 1 + pad)
    crop = yellow[y_start:y_stop, x_start:x_stop]
    band_h, band_w = crop.shape
    dilated = np.zeros((band_h, band_w), dtype=bool)
    for dy in range(-pad, pad + 1):
        for dx in range(-pad, pad + 1):
            dst_y = slice(max(0, dy), band_h + min(0, dy))
            dst_x = slice(max(0, dx), band_w + min(0, dx))
            src_y = slice(max(0, -dy), band_h - max(0, dy))
            src_x = slice(max(0, -dx), band_w - max(0, dx))
            dilated[dst_y, dst_x] |= crop[src_y, src_x]
    ring = dilated & ~crop
    ring_count = int(ring.sum())
    if ring_count < 1:
        return 0.0
    luma = rgb[y_start:y_stop, x_start:x_stop].astype(np.float32).mean(axis=2)
    return float((ring & (luma < DARK_LUMA_MAX)).sum() / ring_count)


def stoplight_snow_screen(rgb: np.ndarray) -> dict:
    """Screen color_val:281. A lantern string can fail. A stoplight cannot pass.

    Strict white misses the snow in the 2026-12-01 Read (luma near 179). The
    bounding-box nest test also false-flags, because sky and street together
    cover the frame while yellow and snow pixels do not overlap. Dark signal
    housings stay ``needs_read``. Pixels never set ``visual_pass``.
    """
    total = float(rgb.shape[0] * rgb.shape[1])
    yellow = color_masks(rgb)["yellow"]
    snow = snow_street_mask(rgb)
    yellow_fraction = float(yellow.sum()) / total
    snow_fraction = float(snow.sum()) / total
    reasons: list[str] = []
    if yellow_fraction < MIN_COLOR_FRAC:
        reasons.append("missing_color:yellow")
    if snow_fraction < MIN_COLOR_FRAC:
        reasons.append("missing_color:snow")
    yellow_count = int(yellow.sum())
    overlap = float(np.logical_and(yellow, snow).sum()) / yellow_count if yellow_count else 0.0
    bright = []
    spread_x: list[float] = []
    dark_rings: list[float] = []
    if yellow_fraction >= MIN_COLOR_FRAC:
        height, width = yellow.shape
        for box in _component_boxes(yellow):
            area, y0, y1, x0, x1 = box
            if not LANTERN_MIN_AREA <= area <= LANTERN_MAX_AREA:
                continue
            center_y = ((y0 + y1) / 2.0) / height
            if center_y > LANTERN_MAX_CENTER_Y:
                continue
            dark_ring = _dark_ring_fraction(rgb, yellow, box)
            dark_rings.append(dark_ring)
            spread_x.extend((x0 / width, (x1 + 1) / width))
            if dark_ring < LANTERN_MAX_DARK_RING:
                bright.append(area)
    xspan = (max(spread_x) - min(spread_x)) if spread_x else 0.0
    lantern = len(bright) >= LANTERN_MIN_COUNT and xspan >= LANTERN_MIN_XSPAN
    if lantern:
        reasons.append("yellow_string_lanterns_not_stoplights")
    return {
        "fractions": {"yellow": yellow_fraction, "snow": snow_fraction},
        "yellow_snow_overlap": overlap,
        "lantern_components": len(bright),
        "lantern_xspan": xspan,
        "median_dark_ring": float(np.median(dark_rings)) if dark_rings else None,
        "pixels_cannot_confirm_stoplight": True,
        "reasons": reasons,
        "likely_fail": bool(reasons),
    }


def preflag_rgb(rgb: np.ndarray, prompt_id: str) -> dict:
    """Return a noun preflag. ``needs_read`` is not a pass."""
    reasons: list[str] = []
    detail: dict = {"cannot_confirm_noun": True}
    if prompt_id == "color_val:281":
        screen = stoplight_snow_screen(rgb)
        detail["stoplight_snow"] = screen
        detail["noun_limit"] = (
            "Pixels can flag a string of yellow boxes with no dark signal housing. "
            "They cannot confirm a stoplight. needs_read is not a pass."
        )
        reasons.extend(screen["reasons"])
    elif prompt_id in COLOR_PAIRS:
        first, second = COLOR_PAIRS[prompt_id]
        color = color_binding_flags(rgb, first, second)
        detail["color"] = color
        reasons.extend(color["reasons"])
        if prompt_id == "color_val:134":
            fusion = yellow_red_vessel_fusion(rgb)
            detail["color_fusion"] = fusion
            detail["noun_limit"] = (
                "Pixels can flag yellow and red mixed on one vessel, or a tan "
                "blob counted as the yellow book. They cannot confirm a book "
                "or a vase. needs_read is not a pass."
            )
            reasons.extend(fusion["reasons"])
    elif prompt_id == "shape_val:83":
        fraction = axis_aligned_fraction(rgb)
        detail["axis_aligned_fraction"] = fraction
        if fraction < AXIS_ALIGNED_MIN:
            reasons.append("weak_axis_aligned_edges")
    elif prompt_id == "shape_val:181":
        peaks = skyline_peak_count(rgb)
        detail["skyline_peaks"] = peaks
        if peaks < 2:
            reasons.append("fewer_than_two_skyline_peaks")
    else:
        reasons.append("no_pixel_test_for_prompt")
        detail["cannot_confirm_noun"] = True
    pixel_reasons = [reason for reason in reasons if reason != "no_pixel_test_for_prompt"]
    if pixel_reasons:
        auto_flag = "likely_fail"
    else:
        auto_flag = "needs_read"
    return {
        "prompt_id": prompt_id,
        "auto_flag": auto_flag,
        "reasons": reasons,
        "detail": detail,
        "visual_pass": None,
        "heuristic_is_not_a_visual_pass": True,
        "equal_cat_scored": False,
    }


def _reward_drop(row: dict) -> bool | None:
    start = row.get("identity_weighted_reward_loss")
    best = row.get("best_weighted_reward_loss")
    if start is None or best is None:
        return None
    return float(best) < float(start)


def _joint_ir_selection(row: dict) -> dict:
    """Log whether the saved PNG follows joint argmin, not ImageReward-only argmin."""
    selection = row.get("selection") or {}
    joint = row.get("joint_best_idx", selection.get("joint_best_idx"))
    ir = row.get("ir_best_idx", selection.get("ir_best_idx"))
    best = row.get("best_index")
    diverged: bool | None = None
    if joint is not None and ir is not None:
        diverged = int(joint) != int(ir)
    elif selection.get("differs_from_imagereward_only") is not None:
        diverged = bool(selection["differs_from_imagereward_only"])
    saved_is_joint = None
    if joint is not None and best is not None:
        saved_is_joint = int(best) == int(joint)
    ir_only_lower_loss = None
    trace = row.get("trace")
    if diverged and isinstance(trace, list) and joint is not None and ir is not None:
        try:
            ir_only_lower_loss = float(trace[int(ir)]["weighted_reward_loss"]) < float(
                trace[int(joint)]["weighted_reward_loss"]
            )
        except (IndexError, KeyError, TypeError, ValueError):
            ir_only_lower_loss = None
    return {
        "joint_best_idx": joint,
        "ir_best_idx": ir,
        "best_index": best,
        "joint_ir_diverged": diverged,
        "saved_latent_is_joint_argmin": saved_is_joint,
        "ir_only_index_not_saved_png": diverged is True,
        "ir_only_had_lower_joint_weighted_loss": ir_only_lower_loss,
        "imagereward_only_is_not_the_selection_key": selection.get("imagereward_only_is_not_the_selection_key"),
    }


def _label_for(labels: dict | None, prompt_id: str) -> dict | None:
    if not labels:
        return None
    rows = labels.get("items") or labels.get("prompts") or []
    for item in rows:
        if item.get("prompt_id") == prompt_id:
            return item
    return None


def analyze(
    scores: dict | None,
    image_dir: Path | None,
    labels: dict | None = None,
    read_passes: dict | None = None,
    override_heuristic: bool = False,
) -> dict:
    if gate_digest() != GATE_DIGEST:
        raise RuntimeError("gate digest drifted")
    by_id = {}
    schema_ok = True
    kernel_claimed_pass = False
    if scores is None:
        schema_ok = False
        rows_in = [
            {
                "prompt_id": row["prompt_id"],
                "category": row["category"],
                "text": row["text"],
                "best_png": None,
            }
            for row in GATE_PROMPTS
        ]
        status = "gate_images_not_landed"
    else:
        schema_ok = scores.get("schema") == SCORE_SCHEMA
        kernel_claimed_pass = scores.get("phase_a_passed") is True or scores.get("equal_cat_scored") is True
        rows_in = list(scores.get("results") or [])
        status = "scored_file"
    image_dir = Path(image_dir) if image_dir else None
    analyzed = []
    for row in rows_in:
        prompt_id = row["prompt_id"]
        best_name = row.get("best_png")
        path = None
        if image_dir is not None and best_name:
            candidate = image_dir / str(best_name)
            if candidate.is_file():
                path = candidate
        if path is None:
            flag = {
                "prompt_id": prompt_id,
                "auto_flag": "image_absent",
                "reasons": ["image_absent"],
                "detail": {"cannot_confirm_noun": True},
                "visual_pass": None,
                "heuristic_is_not_a_visual_pass": True,
                "equal_cat_scored": False,
            }
        else:
            flag = preflag_rgb(load_rgb(path), prompt_id)
            flag["image"] = str(path)
        flag["category"] = row.get("category")
        flag["official_text"] = row.get("text") or next(
            item["text"] for item in GATE_PROMPTS if item["prompt_id"] == prompt_id
        )
        flag["attribute_slots"] = list(ATTRIBUTE_SLOTS[prompt_id])
        flag["required_for_phase_a"] = prompt_id in REQUIRED_NOUN_IDS
        flag["reward_dropped"] = _reward_drop(row)
        flag["reward_delta_is_not_a_pass"] = True
        if flag["reward_dropped"]:
            flag["reasons"] = list(flag["reasons"]) + ["reward_dropped_still_not_a_pass"]
        sel = _joint_ir_selection(row)
        flag.update(sel)
        if sel.get("saved_latent_is_joint_argmin") is False:
            flag["reasons"] = list(flag["reasons"]) + ["saved_index_not_joint_argmin"]
            flag["auto_flag"] = "kernel_selection_error"
        elif sel.get("joint_ir_diverged") is True:
            flag["reasons"] = list(flag["reasons"]) + ["ir_only_index_differs_joint_saved"]
            if prompt_id in REQUIRED_NOUN_IDS:
                flag["reasons"] = list(flag["reasons"]) + ["noun_gate_rejects_ir_only_winner"]
            if flag["reward_dropped"]:
                flag["reasons"] = list(flag["reasons"]) + ["ir_only_would_not_be_this_png_even_if_ir_rose"]
        label = _label_for(labels, prompt_id)
        if label:
            flag["failure_modes"] = list(label.get("failure_modes") or [])
            flag["read_checklist"] = list(label.get("read_checklist") or [])
            flag["negative_prompt"] = label.get("negative_prompt")
            critique = label.get("binding_critique")
            if isinstance(critique, str) and critique.strip():
                flag["binding_critique"] = critique.strip()
            flag["label_source"] = "openrouter_failure_labels"
            flag["critique_role"] = "post_hoc_metadata"
        elif prompt_id in README_CHECKS:
            flag["failure_modes"] = []
            flag["read_checklist"] = list(README_CHECKS[prompt_id])
            flag["label_source"] = "readme_noun_table"
        else:
            flag["label_source"] = "none"
        flag["replaces_official_prompt"] = False
        analyzed.append(flag)
    required = [row for row in analyzed if row["prompt_id"] in REQUIRED_NOUN_IDS]
    images_ok = len(required) == len(REQUIRED_NOUN_IDS) and all(
        row["auto_flag"] != "image_absent" for row in required
    )
    read_ok = bool(read_passes) and all(read_passes.get(prompt_id) is True for prompt_id in REQUIRED_NOUN_IDS)
    predicted_miss = [row["prompt_id"] for row in required if row["auto_flag"] == "likely_fail"]
    kernel_selection_errors = [row["prompt_id"] for row in analyzed if row.get("auto_flag") == "kernel_selection_error"]
    joint_ir_diverged = [row["prompt_id"] for row in analyzed if row.get("joint_ir_diverged") is True]
    required_joint_ir_diverged = [row["prompt_id"] for row in required if row.get("joint_ir_diverged") is True]
    if not images_ok:
        blip_allowed = False
        blip_reason = "required_png_missing"
    elif not read_ok:
        blip_allowed = False
        blip_reason = "read_not_recorded"
    elif kernel_selection_errors:
        blip_allowed = False
        blip_reason = "kernel_saved_non_joint_latent"
    elif predicted_miss and not override_heuristic:
        blip_allowed = False
        blip_reason = "heuristic_predicted_miss"
    else:
        blip_allowed = True
        blip_reason = "read_pass" if not predicted_miss else "read_pass_heuristic_overridden"
    return {
        "schema": SCHEMA,
        "ts": datetime.now(timezone.utc).isoformat(),
        "status": status,
        "measured_run": False,
        "scores_schema_ok": schema_ok,
        "kernel_claimed_pass_ignored": kernel_claimed_pass,
        "official_gate_digest_sha256": GATE_DIGEST,
        "replaces_gate_prompts": False,
        "visual_pass": None,
        "phase_a_passed": None,
        "equal_cat_scored": False,
        "clears_random_0_6135": False,
        "equal_cat_random": RANDOM_EQUAL_CAT,
        "equal_cat_teacher": TEACHER_EQUAL_CAT,
        "gap_vs_random": None,
        "blip_allowed": blip_allowed,
        "blip_reason": blip_reason,
        "heuristic_predicted_miss": predicted_miss,
        "kernel_selection_error_prompt_ids": kernel_selection_errors,
        "joint_ir_diverged_prompt_ids": joint_ir_diverged,
        "required_joint_ir_diverged_prompt_ids": required_joint_ir_diverged,
        "override_heuristic": bool(override_heuristic),
        "required_prompt_ids": list(REQUIRED_NOUN_IDS),
        "n_rows": len(analyzed),
        "n_likely_fail": sum(row["auto_flag"] == "likely_fail" for row in analyzed),
        "n_image_absent": sum(row["auto_flag"] == "image_absent" for row in analyzed),
        "n_needs_read": sum(row["auto_flag"] == "needs_read" for row in analyzed),
        "rows": analyzed,
        "note": (
            "Pixel flags are a screen before Read and before BLIP. "
            "They are not Equal-cat BLIP-VQA and they do not replace the 15 official gate prompts."
        ),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", type=Path, default=None)
    parser.add_argument("--images", type=Path, default=None)
    parser.add_argument("--labels", type=Path, default=None)
    parser.add_argument("--read-json", type=Path, default=None)
    parser.add_argument("--override-heuristic", action="store_true")
    parser.add_argument("--calibrate", type=Path, default=None)
    parser.add_argument("--calibrate-prompt", default="color_val:193")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    scores = json.loads(args.scores.read_text()) if args.scores else None
    labels = json.loads(args.labels.read_text()) if args.labels else None
    read_passes = json.loads(args.read_json.read_text()) if args.read_json else None
    report = analyze(
        scores,
        args.images,
        labels=labels,
        read_passes=read_passes,
        override_heuristic=args.override_heuristic,
    )
    out = args.out
    _write(out / "noun_preflags.json", report)
    if args.calibrate:
        if args.calibrate_prompt not in ATTRIBUTE_SLOTS:
            raise SystemExit(f"unknown prompt {args.calibrate_prompt}")
        calibration = preflag_rgb(load_rgb(args.calibrate), args.calibrate_prompt)
        calibration.update({
            "schema": "gate-noun-preflag-calibration-v1",
            "image": str(args.calibrate),
            "not_a_gate_score": True,
            "not_blip": True,
            "clears_random_0_6135": False,
            "equal_cat_scored": False,
            "official_text_unchanged": True,
        })
        _write(out / "calibration.json", calibration)
    summary = {
        "status": report["status"],
        "blip_allowed": report["blip_allowed"],
        "blip_reason": report["blip_reason"],
        "n_likely_fail": report["n_likely_fail"],
        "n_image_absent": report["n_image_absent"],
        "n_needs_read": report["n_needs_read"],
        "clears_random_0_6135": False,
        "equal_cat_scored": False,
    }
    print(json.dumps(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
