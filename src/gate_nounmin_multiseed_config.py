#!/usr/bin/env python3
"""Dec5 config + dry-run for multi-seed noun-min rerank on required gate nouns.

Does not load SD-Turbo. Emits a JSON plan the Kaggle gate can follow after GPU
refresh: for each REQUIRED_NOUN_ID, run K joint trajectories (different
pipe/noise seeds), decode best frames, pick argmax noun-min CLIP over
ATTRIBUTE_SLOTS, then human Read still required.

Not Equal-cat BLIP-VQA.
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
    BASE_SEED,
    required_noun_multiseed_plan,
)

OUT = ROOT / "artifacts/gate_nounmin_multiseed_plan_2026-12-02.json"
DEFAULT_K = 4


def build_plan(k: int = DEFAULT_K) -> dict:
    plan = required_noun_multiseed_plan(k=k)
    plan["ts"] = datetime.now(timezone.utc).isoformat()
    plan["base_seed"] = BASE_SEED
    plan["note"] = (
        "Add-on after single-seed Phase A or instead for required nouns only. "
        "Human Read still required. Does not clear Equal-cat 0.6135."
    )
    plan["local_evidence"] = [
        "artifacts/reports/noun_min_bon_gate_nouns_2026-12-02/REPORT.md",
        "artifacts/reports/noun_min_bon_gate15_merged_2026-12-02/REPORT.md",
        "artifacts/gate_dec5_nounmin_rerank_note.md",
    ]
    return plan


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=DEFAULT_K)
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()
    plan = build_plan(args.k)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(plan, indent=2) + "\n")
    print(json.dumps({k: plan[k] for k in plan if k != "trajectories"}, indent=2))


if __name__ == "__main__":
    main()
