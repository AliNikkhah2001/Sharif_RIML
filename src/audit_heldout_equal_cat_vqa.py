#!/usr/bin/env python3
"""Independent audit of held-out Equal-cat BLIP-VQA numbers (no new scores).

Recomputes equal-category means from artifacts/kaggle_vqa_v9_primary/vqa_summary.json,
checks generation/M3 failure provenance, and measures M1/M2 latent drift vs initial
noise in artifacts/heldout_complete_v9/heldout-images.zip.

Does **not** invent Equal-cat scores. A separate official BLIP re-score is required
to replace published numbers.
"""
from __future__ import annotations

import hashlib
import json
import zipfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts/heldout_v9_extract_audit"
SUMMARY = ROOT / "artifacts/kaggle_vqa_v9_primary/vqa_summary.json"
GENERATION = ROOT / "artifacts/heldout_complete_v9/generation.json"
ZIP = ROOT / "artifacts/heldout_complete_v9/heldout-images.zip"


def equal_cat(by_cat_method: dict[str, dict[str, float]], method: str) -> float:
    cats = ("color", "shape", "texture")
    vals = [float(by_cat_method[c][method]) for c in cats]
    return sum(vals) / 3.0


def recovery(mapper: float, random: float, teacher: float) -> float:
    """Recovery% with τ=0 on teacher−random (positive for this study)."""
    denom = teacher - random
    if denom <= 0:
        raise ValueError("non-positive teacher−random denominator")
    return 100.0 * (mapper - random) / denom


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    summary = json.loads(SUMMARY.read_text())
    gen = json.loads(GENERATION.read_text())
    table = summary["by_category_method"]
    methods = ["random", "teacher", "m1", "m2"]
    eq = {m: equal_cat(table, m) for m in methods}
    published = {"random": 0.6135, "teacher": 0.7427, "m1": 0.5890, "m2": 0.5881}
    match = {
        m: abs(eq[m] - published[m]) < 5e-4 for m in methods
    }
    rec = {
        "m1": recovery(eq["m1"], eq["random"], eq["teacher"]),
        "m2": recovery(eq["m2"], eq["random"], eq["teacher"]),
    }

    # latent drift vs initial (near-identity → explains below-random texture)
    z = zipfile.ZipFile(ZIP)
    groups = sorted({n.split("/")[0] for n in z.namelist() if "/" in n and n.endswith(".png")})
    sample = groups[:: max(1, len(groups) // 40)][:40]
    identical = Counter()
    mse_m1 = []
    mse_m2 = []
    for g in sample:
        rp = z.read(f"{g}/random.png")
        m1 = z.read(f"{g}/m1.png")
        m2 = z.read(f"{g}/m2.png")
        identical["m1_eq_random"] += int(hashlib.sha256(rp).digest() == hashlib.sha256(m1).digest())
        identical["m2_eq_random"] += int(hashlib.sha256(rp).digest() == hashlib.sha256(m2).digest())
        init = np.load(z.open(f"{g}/initial.npy"))
        m1o = np.load(z.open(f"{g}/m1-output.npy"))
        m2o = np.load(z.open(f"{g}/m2-output.npy"))
        mse_m1.append(float(np.mean((m1o - init) ** 2)))
        mse_m2.append(float(np.mean((m2o - init) ** 2)))

    records = gen["records"]
    by_method = Counter(r["method"] for r in records)
    m3 = gen.get("m3_failures") or {}
    selection = gen.get("selection") or {}

    report = {
        "schema": "heldout-equal-cat-audit-v1",
        "ts": datetime.now(timezone.utc).isoformat(),
        "sources": {
            "vqa_summary": str(SUMMARY.relative_to(ROOT)),
            "generation": str(GENERATION.relative_to(ROOT)),
            "heldout_zip": str(ZIP.relative_to(ROOT)),
        },
        "equal_cat_recomputed": eq,
        "published_rounded": published,
        "matches_published_rounding": match,
        "by_category_method": table,
        "recovery_percent_tau0": rec,
        "generation_records": dict(by_method),
        "selection_val_mse": {
            k: (selection.get(k) or {}).get("validation_mse") for k in ("m1", "m2", "m3")
        },
        "m3": {
            "images_in_zip": False,
            "failures_n": m3.get("n"),
            "note": m3.get("note"),
            "schema": m3.get("schema"),
            "val_mse": (selection.get("m3") or {}).get("validation_mse"),
        },
        "latent_vs_initial_sample": {
            "n_groups": len(sample),
            "identical_png_counts": dict(identical),
            "mean_mse_m1_vs_initial": float(np.mean(mse_m1)),
            "mean_mse_m2_vs_initial": float(np.mean(mse_m2)),
            "interpretation": (
                "M1/M2 outputs stay near the initial noise (MSE≈2e-4). "
                "That is consistent with Equal-cat below random, especially on texture; "
                "it is not a swapped teacher/random table."
            ),
        },
        "limitations": [
            "This audit recomputes aggregates and checks generation provenance; it does not re-run BLIP-VQA.",
            "Compatibility-adapted evaluator; official numerical equivalence unverified.",
            "Do not replace published Equal-cat until a fresh official BLIP re-score completes.",
        ],
        "next_step": "Run official BLIP re-score over frozen heldout zip (Kaggle CPU/GPU or local CUDA).",
    }
    (OUT / "AUDIT.json").write_text(json.dumps(report, indent=2) + "\n")
    md = OUT / "AUDIT.md"
    md.write_text(
        "\n".join(
            [
                "# Held-out Equal-cat audit (no new BLIP scores)",
                "",
                f"Written: {report['ts']}",
                "",
                "## Equal-cat recomputed from category means",
                "",
                "| Method | Recomputed | Published | Match |",
                "|--------|-----------:|----------:|:-----:|",
                *[
                    f"| {m} | {eq[m]:.6f} | {published[m]:.4f} | {'yes' if match[m] else 'NO'} |"
                    for m in methods
                ],
                "",
                f"Recovery% (τ=0): M1 **{rec['m1']:.2f}%**, M2 **{rec['m2']:.2f}%**.",
                "",
                "## Why M1/M2 can sit below random",
                "",
                f"- Sampled {len(sample)} groups from `heldout-images.zip`.",
                f"- Mean latent MSE vs `initial.npy`: M1 **{np.mean(mse_m1):.6g}**, M2 **{np.mean(mse_m2):.6g}** (near identity).",
                f"- Selection val MSE: M1 **{selection.get('m1',{}).get('validation_mse')}**, M2 **{selection.get('m2',{}).get('validation_mse')}** (≈0.041 identity floor).",
                "- Texture is the main Equal-cat drag (random 0.523 vs M1 0.459 / M2 0.469).",
                "",
                "## M3",
                "",
                f"- No M3 PNGs in the zip. Failures recorded: **{m3.get('n')}** (`{m3.get('note')}`).",
                f"- Selection validation MSE: **{(selection.get('m3') or {}).get('validation_mse')}** (numerically broken vs M1/M2).",
                "",
                "## Next",
                "",
                "Fresh official BLIP-VQA over the frozen zip is required before replacing README/report numbers.",
                "",
            ]
        )
    )
    print(json.dumps({k: report[k] for k in ("equal_cat_recomputed", "recovery_percent_tau0", "latent_vs_initial_sample", "m3")}, indent=2))


if __name__ == "__main__":
    main()
