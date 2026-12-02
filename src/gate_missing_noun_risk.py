#!/usr/bin/env python3
"""Flag gate prompts that need mandatory human Read (CPU, no torch/MPS).

Given a downloaded ``scores.json`` and optional prompt text, mark rows where
pixels or reward deltas cannot clear CompBench binding — especially the three
Phase A noun gates and prompts where v3 showed ImageReward↑ with binding fail.

This does not load SD-Turbo, invent BLIP scores, or set ``visual_pass``.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "notebooks" / "kaggle_short_reno_gate"))

from short_reno_gate_entry import (  # noqa: E402
    BINDING_NOUNS,
    GATE_PROMPTS,
    REQUIRED_NOUN_IDS,
)

SCHEMA = "gate-mandatory-read-v1"

# Measured v3 ImageReward-only TTO: large ΔIR with binding still wrong (2026-12-01).
V3_IR_UP_BINDING_FAIL = (
    "color_val:281",
    "color_val:136",
    "shape_val:83",
    "shape_val:181",
    "color_val:193",
    "shape_val:297",
    "color_val:134",
    "texture_val:72",
)

_STOP = {
    "big",
    "small",
    "round",
    "square",
    "many",
    "pyramidal",
    "conical",
    "brown",
    "blue",
    "red",
    "yellow",
    "green",
    "rubber",
    "plastic",
    "fluffy",
    "metallic",
    "fabric",
    "leather",
    "glass",
    "snow",
    "covered",
}


def _prompt_map(extra: dict[str, str] | None = None) -> dict[str, str]:
    base = {row["prompt_id"]: row["text"] for row in GATE_PROMPTS}
    if extra:
        base.update(extra)
    return base


def extract_counted_noun_phrases(text: str) -> list[str]:
    """Cheap noun phrases from CompBench-style ``a X and a Y`` prompts."""
    phrases: list[str] = []
    chunks = re.split(r"\s+and\s+", text, flags=re.IGNORECASE)
    for chunk in chunks:
        match = re.search(r"\b(?:a|an|the)\s+(.+)$", chunk.strip(), re.IGNORECASE)
        if not match:
            continue
        phrase = " ".join(match.group(1).lower().split())
        if not phrase or phrase in _STOP:
            continue
        phrases.append(phrase[:64])
    return phrases


def _ir_lifted(row: dict) -> bool:
    start = row.get("ir_start") or row.get("image_reward_start")
    end = row.get("ir_best") or row.get("image_reward_best")
    try:
        start_f = float(start)
        end_f = float(end)
    except (TypeError, ValueError):
        return False
    return end_f > start_f + 1e-4


def assess_row(row: dict, text: str) -> dict:
    prompt_id = str(row.get("prompt_id") or "")
    reasons: list[str] = []
    if prompt_id in REQUIRED_NOUN_IDS:
        reasons.append("phase_a_noun_gate")
    for needle in BINDING_NOUNS.get(prompt_id, ()):
        if needle.lower() not in text.lower():
            reasons.append("binding_noun_not_in_prompt_text")
    if prompt_id in V3_IR_UP_BINDING_FAIL:
        reasons.append("v3_ir_up_binding_fail_precedent")
    joint = row.get("joint_best_idx")
    ir_idx = row.get("ir_best_idx")
    if joint is not None and ir_idx is not None and int(joint) != int(ir_idx):
        reasons.append("joint_ir_diverged_saved_not_ir_argmin")
    if _ir_lifted(row):
        reasons.append("image_reward_lifted_pixels_insufficient")
    if row.get("visual_pass") is True:
        return {
            "prompt_id": prompt_id,
            "mandatory_read": False,
            "reasons": ["human_read_pass_recorded"],
            "counted_noun_phrases": extract_counted_noun_phrases(text),
        }
    mandatory = bool(reasons) or bool(BINDING_NOUNS.get(prompt_id))
    return {
        "prompt_id": prompt_id,
        "mandatory_read": mandatory,
        "reasons": reasons or (["binding_noun_checklist"] if mandatory else []),
        "counted_noun_phrases": extract_counted_noun_phrases(text),
        "prompt_text": text,
    }


def load_scores(path: Path) -> list[dict]:
    payload = json.loads(path.read_text())
    if isinstance(payload, list):
        return payload
    if isinstance(payload, dict):
        rows = payload.get("rows") or payload.get("scores") or payload.get("items")
        if isinstance(rows, list):
            return rows
    raise ValueError(f"{path}: expected list of score rows")


def build_report(
    scores: list[dict],
    prompt_text: dict[str, str] | None = None,
) -> dict:
    pmap = _prompt_map(prompt_text)
    assessed = []
    for row in scores:
        pid = str(row.get("prompt_id") or "")
        text = pmap.get(pid, row.get("prompt") or row.get("text") or "")
        assessed.append(assess_row(row, text))
    mandatory = [r for r in assessed if r["mandatory_read"]]
    return {
        "schema": SCHEMA,
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "n_rows": len(assessed),
        "n_mandatory_read": len(mandatory),
        "mandatory_prompt_ids": [r["prompt_id"] for r in mandatory],
        "rows": assessed,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", type=Path, required=True, help="Downloaded scores.json")
    parser.add_argument("--out", type=Path, help="Write JSON report (default stdout)")
    args = parser.parse_args(argv)
    report = build_report(load_scores(args.scores))
    text = json.dumps(report, indent=2, ensure_ascii=True) + "\n"
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text)
    else:
        sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())