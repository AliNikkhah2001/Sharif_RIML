#!/usr/bin/env python3
"""Refresh INTERIM_STATUS.md from live status + Read audits (CPU-safe)."""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "artifacts/reports/massive_clear_feat_5k_2026-12-03"


def main() -> int:
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_OUT
    st = json.loads((out / "status.json").read_text(encoding="utf-8"))
    audits = sorted(out.glob("read_audit_majors_*.json"))
    if not audits:
        print("no read_audit file", file=sys.stderr)
        return 1
    ra = json.loads(audits[-1].read_text(encoding="utf-8"))
    verdict = None
    pers_p = out / "eval" / "persistence_report.json"
    if pers_p.is_file():
        pers = json.loads(pers_p.read_text(encoding="utf-8"))
        verdict = (pers.get("persistence") or {}).get("verdict") or pers.get("verdict")
    counts = st.get("counts") or {}
    body = (
        "# Interim status — massive clear-feat (not a breakthrough claim)\n\n"
        f"Updated: {datetime.now(timezone.utc).isoformat()}\n\n"
        "## Tier A (BLIP-rr only — `not_equal_cat_blip`)\n"
        f"- **Train quota:** **{st.get('n_success')}** / 2000 (val excluded; retarget)\n"
        f"- Majors Δ≥0.20: {counts.get('major_total')}\n"
        f"- Metric val persistence: **{verdict}**\n\n"
        "## Tier B (Read)\n"
        f"- PASS/SOFT: **{ra.get('tier_b_pass_count')}** / {ra.get('n_audits')} audits\n\n"
        "## Equal-cat\n"
        "**Not measured** until sealed CompBench BLIP-VQA run (Kaggle GPU).\n\n"
        "## ACTIVE GOAL\n"
        "**NOT COMPLETE** — see GOAL_STATUS.md / EVALUATOR_GOAL_AUDIT_*.md.\n"
    )
    (out / "INTERIM_STATUS.md").write_text(body, encoding="utf-8")
    print(
        json.dumps(
            {
                "quota": st.get("n_success"),
                "tier_b": ra.get("tier_b_pass_count"),
                "n_audits": ra.get("n_audits"),
                "persistence": verdict,
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
