#!/usr/bin/env python3
"""Residual statistics on joint partial teacher export Δ = z* - z0.

CPU only. Writes JSON under artifacts/teacher_residual_stats_2026-12-01/.
Not a promotion metric.
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import torch
from safetensors.torch import load_file

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

EXPORT = ROOT / "artifacts/mapper_export_expscale_partial_v1"
DEFAULT_OUT = ROOT / "artifacts/teacher_residual_stats_2026-12-01"


def _flat_cosine(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return torch.nn.functional.cosine_similarity(a.flatten(1), b.flatten(1), dim=1)


def split_stats(z0: torch.Tensor, z1: torch.Tensor, rows: list[dict] | None) -> dict:
    delta = z1 - z0
    flat_d = delta.flatten(1)
    flat_z0 = z0.flatten(1)
    flat_z1 = z1.flatten(1)
    d_norm = flat_d.norm(dim=1)
    z0_norm = flat_z0.norm(dim=1).clamp_min(1e-12)
    z1_norm = flat_z1.norm(dim=1).clamp_min(1e-12)

    cos_z0_z1 = _flat_cosine(z0, z1)
    cos_z0_delta = _flat_cosine(z0, delta)
    mse_per = (delta.square().mean(dim=(1, 2, 3)))
    var_z0 = z0.var(unbiased=False)
    var_delta = delta.var(unbiased=False)
    frac_explained = float((var_delta / (var_z0 + var_delta)).item()) if (var_z0 + var_delta) > 0 else 0.0

    by_cat: dict[str, dict] = {}
    if rows and len(rows) == len(z0):
        buckets: dict[str, list[int]] = defaultdict(list)
        for i, row in enumerate(rows):
            buckets[row.get("category", "unknown")].append(i)
        for cat, idx in sorted(buckets.items()):
            ii = torch.tensor(idx, dtype=torch.long)
            by_cat[cat] = {
                "n": len(idx),
                "mean_delta_l2": float(d_norm[ii].mean()),
                "mean_cos_z0_z1": float(cos_z0_z1[ii].mean()),
                "mean_pair_mse": float(mse_per[ii].mean()),
            }

    within_prompt: list[float] = []
    if rows and len(rows) == len(z0):
        by_prompt: dict[str, list[int]] = defaultdict(list)
        for i, row in enumerate(rows):
            by_prompt[row["prompt_id"]].append(i)
        for _pid, idx in by_prompt.items():
            if len(idx) < 2:
                continue
            sub = flat_d[idx]
            for a in range(len(idx)):
                for b in range(a + 1, len(idx)):
                    within_prompt.append(
                        float(torch.nn.functional.cosine_similarity(sub[a : a + 1], sub[b : b + 1]).item())
                    )

    return {
        "n": int(z0.shape[0]),
        "mean_delta_l2": float(d_norm.mean()),
        "std_delta_l2": float(d_norm.std(unbiased=False)),
        "median_delta_l2": float(d_norm.median()),
        "mean_delta_l2_over_z0": float((d_norm / z0_norm).mean()),
        "mean_cosine_z0_z_star": float(cos_z0_z1.mean()),
        "std_cosine_z0_z_star": float(cos_z0_z1.std(unbiased=False)),
        "mean_cosine_z0_delta": float(cos_z0_delta.mean()),
        "mean_pair_mse_z0_vs_z_star": float(mse_per.mean()),
        "identity_mse": float(mse_per.mean()),
        "var_z0": float(var_z0.item()),
        "var_delta": float(var_delta.item()),
        "fraction_variance_explained_by_delta": frac_explained,
        "delta_over_z0_rms_ratio": float((delta.square().mean().sqrt() / z0.square().mean().sqrt()).item()),
        "within_prompt_delta_cosine": {
            "n_pairs": len(within_prompt),
            "mean": float(sum(within_prompt) / len(within_prompt)) if within_prompt else None,
        },
        "by_category": by_cat,
    }


def main() -> None:
    summary_path = EXPORT / "summary.json"
    if not summary_path.is_file():
        raise SystemExit(f"missing export summary: {summary_path}")
    summary = json.loads(summary_path.read_text())
    rows_by_split: dict[str, list[dict]] = defaultdict(list)
    for row in summary.get("rows", []):
        rows_by_split[row["split"]].append(row)

    out: dict = {
        "schema": "teacher-residual-stats-v1",
        "ts": datetime.now(timezone.utc).isoformat(),
        "export": str(EXPORT.relative_to(ROOT)),
        "manifest_sha256": summary.get("manifest_sha256"),
        "present": summary.get("present"),
        "splits": {},
        "diagnosis_hints": [],
    }

    for split in ("train", "validation"):
        path = EXPORT / f"{split}.safetensors"
        tensors = load_file(path)
        z0 = tensors["initial_latent"].float()
        z1 = tensors["optimized_latent"].float()
        stats = split_stats(z0, z1, rows_by_split.get(split))
        out["splits"][split] = stats

    val = out["splits"].get("validation", {})
    if val:
        if val.get("mean_cosine_z0_z_star", 0) > 0.99:
            out["diagnosis_hints"].append("z0 and z* nearly colinear — scalar MSE rewards shrinking toward identity.")
        if val.get("fraction_variance_explained_by_delta", 0) < 0.01:
            out["diagnosis_hints"].append("Δ explains negligible latent variance — feedforward Δ regression is near ill-posed.")
        wp = val.get("within_prompt_delta_cosine", {})
        if wp.get("mean") is not None and abs(wp["mean"]) < 0.05:
            out["diagnosis_hints"].append(
                "Within-prompt Δ directions are nearly orthogonal across seeds — multi-modal; mean-Δ mapper collapses to identity."
            )

    DEFAULT_OUT.mkdir(parents=True, exist_ok=True)
    (DEFAULT_OUT / "residual_stats.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()