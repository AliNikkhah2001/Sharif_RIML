#!/usr/bin/env python3
"""Plot category x method VQA bars from audited vqa_summary.json only."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CANDIDATES = [
    ROOT / "artifacts/kaggle_vqa_v9_primary/vqa_summary.json",
    ROOT / "artifacts/heldout_vqa/vqa_summary.json",
]


def main() -> int:
    path = next((c for c in CANDIDATES if c.is_file()), None)
    if path is None:
        raise SystemExit("no vqa_summary.json yet")
    summary = json.loads(path.read_text())
    table = summary["by_category_method"]
    methods = summary.get("methods") or ["random", "teacher", "m1", "m2"]
    cats = sorted(table)
    fig, ax = plt.subplots(figsize=(7.2, 3.0), constrained_layout=True)
    x = np.arange(len(cats))
    width = 0.8 / max(len(methods), 1)
    colors = ["#4c78a8", "#f58518", "#54a24b", "#e45756", "#b279a2"]
    for i, m in enumerate(methods):
        vals = [table[c].get(m) for c in cats]
        ax.bar(x + i * width, vals, width, label=m, color=colors[i % len(colors)])
    ax.set_xticks(x + width * (len(methods) - 1) / 2)
    ax.set_xticklabels(cats)
    ax.set_ylabel("BLIP-VQA mean")
    ax.set_title("Held-out Disentangled BLIP-VQA (audited; compatibility-adapted)")
    ax.legend(fontsize=8, ncol=len(methods))
    ax.set_ylim(0, 1.05)
    out = ROOT / "reports/figures/measured/heldout_vqa_by_category.pdf"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    print("wrote", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
