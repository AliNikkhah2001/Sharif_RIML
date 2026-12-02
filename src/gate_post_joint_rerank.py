#!/usr/bin/env python3
"""CPU helper: plan post-joint noun-min / BLIP-product rerank for Dec5 gate.

Given K joint ReNO finals per REQUIRED_NOUN_ID (from required_noun_multiseed_plan),
pick among decoded best PNGs by:
  1) noun-min CLIP over ATTRIBUTE_SLOTS, or
  2) Disentangled BLIP slot product (when CUDA/MPS BLIP available).

Does not run SD or ReNO. Does not clear Equal-cat 0.6135.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "notebooks" / "kaggle_short_reno_gate"))

from short_reno_gate_entry import (  # noqa: E402
    ATTRIBUTE_SLOTS,
    REQUIRED_NOUN_IDS,
    pick_argmax_blip_slot_product,
    pick_argmax_noun_min,
    required_noun_multiseed_plan,
)

OUT = ROOT / "artifacts/gate_post_joint_rerank_plan_2026-12-02.json"


def build(k: int = 4, select_after: str = "blip_slot_product") -> dict:
    plan = required_noun_multiseed_plan(k=k, select_after=select_after)
    return {
        "schema": "gate-post-joint-rerank-plan-v2",
        "ts": datetime.now(timezone.utc).isoformat(),
        "required_noun_ids": list(REQUIRED_NOUN_IDS),
        "attribute_slots": {pid: list(ATTRIBUTE_SLOTS[pid]) for pid in REQUIRED_NOUN_IDS},
        "select_after": select_after,
        "joint_multiseed": plan,
        "rerank_order": [
            "decode each joint best latent",
            "score noun-min CLIP over ATTRIBUTE_SLOTS",
            "optional: BLIP slot-product on shortlist (src/blip_rerank_bon_candidates.py)",
            "pick_argmax_noun_min or pick_argmax_blip_slot_product",
            "human Read still required",
        ],
        "local_evidence": [
            "artifacts/reports/blip_rerank_merged_2026-12-02/REPORT.md",
            "artifacts/reports/noun_min_bon_gate15_merged_2026-12-02/REPORT.md",
            "artifacts/gate_dec5_acceptance_checklist.md",
            "artifacts/gate_blip_slot_multiseed_plan_2026-12-02.json",
        ],
        "pick_helpers": {
            "noun_min": "short_reno_gate_entry.pick_argmax_noun_min",
            "blip_slot_product": "short_reno_gate_entry.pick_argmax_blip_slot_product",
        },
        "gate15_blip_rr_mean_delta": 0.362,
        "gate15_blip_rr_frac_improves": 0.93,
        "not_equal_cat_blip": True,
        "human_read_still_required": True,
    }


def demo_pick() -> dict:
    """Tiny unit-style demo that pick_argmax_noun_min prefers higher min."""
    cands = [
        {"id": "weak", "noun_sims": [0.20, 0.40]},
        {"id": "strong", "noun_min": 0.28},
    ]
    return pick_argmax_noun_min(cands)


def demo_blip_pick() -> dict:
    cands = [
        {"id": "weak", "blip_product": 0.10},
        {"id": "strong", "blip_slots": [0.95, 0.91]},
    ]
    return pick_argmax_blip_slot_product(cands)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument(
        "--select-after",
        default="blip_slot_product",
        choices=("noun_min_clip_over_slots", "blip_slot_product"),
    )
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()
    plan = build(args.k, select_after=args.select_after)
    plan["demo_pick_id"] = demo_pick()["id"]
    plan["demo_blip_pick_id"] = demo_blip_pick()["id"]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(plan, indent=2) + "\n")
    print(json.dumps({k: plan[k] for k in plan if k != "joint_multiseed"}, indent=2))


if __name__ == "__main__":
    main()
