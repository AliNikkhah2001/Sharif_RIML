#!/usr/bin/env python3
"""Merge required-noun BoN summary with all-gate BoN summary into one report."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
A = ROOT / "artifacts/reports/noun_min_bon_gate_nouns_2026-12-02/summary.json"
B = ROOT / "artifacts/reports/noun_min_bon_all_gate_2026-12-02/summary.json"
OUT = ROOT / "artifacts/reports/noun_min_bon_gate15_merged_2026-12-02"


def main() -> None:
    if not A.is_file() or not B.is_file():
        raise SystemExit(f"missing summaries A={A.is_file()} B={B.is_file()}")
    a = json.loads(A.read_text())
    b = json.loads(B.read_text())
    by_id = {r["prompt_id"]: r for r in a["results"]}
    for r in b["results"]:
        by_id[r["prompt_id"]] = r
    rows = list(by_id.values())
    mean_d = sum(r["delta_noun_min"] for r in rows) / max(len(rows), 1)
    frac = sum(1 for r in rows if r["delta_noun_min"] > 0) / max(len(rows), 1)
    OUT.mkdir(parents=True, exist_ok=True)
    summary = {
        "schema": "noun-min-bon-gate15-merged-v1",
        "ts": datetime.now(timezone.utc).isoformat(),
        "n_prompts": len(rows),
        "mean_delta_noun_min": mean_d,
        "frac_noun_min_improves": frac,
        "not_equal_cat_blip": True,
        "sources": [str(A.relative_to(ROOT)), str(B.relative_to(ROOT))],
        "results": rows,
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    lines = [
        "# Merged noun-min BoN across gate prompts",
        "",
        f"- Prompts: **{len(rows)}**",
        f"- Frac noun-min > identity: **{frac:.2f}**",
        f"- Mean Δ noun-min: **{mean_d:+.4f}**",
        "- Not Equal-cat BLIP; goal bar **0.6135** unchanged.",
        "",
        "| prompt_id | id noun-min | BoN noun-min | Δ |",
        "|-----------|------------:|-------------:|--:|",
    ]
    for r in sorted(rows, key=lambda x: x["prompt_id"]):
        lines.append(
            f"| {r['prompt_id']} | {r['identity']['noun_min']:.3f} | "
            f"{r['pick_noun_min']['noun_min']:.3f} | {r['delta_noun_min']:+.3f} |"
        )
    (OUT / "REPORT.md").write_text("\n".join(lines) + "\n")
    print(json.dumps({k: summary[k] for k in summary if k != "results"}, indent=2))


if __name__ == "__main__":
    main()
