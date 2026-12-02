#!/usr/bin/env python3
"""Probe multi-modal teacher residuals (CPU): overfit + leave-one-seed-out.

Diagnosis: within-prompt Δ directions are nearly orthogonal across seeds, so a
mean residual collapses to identity. This script checks:
  1) single-pair overfit (capacity / optim)
  2) leave-one-seed-out within the same prompt (transfer across seeds)

Latent MSE only — not Equal-cat BLIP-VQA.
"""
from __future__ import annotations

import json
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import torch
from safetensors.torch import load_file

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from production_mappers import LatentMapper, MapperConfig  # noqa: E402

EXPORT = ROOT / "artifacts/mapper_export_expscale_partial_v1"
OUT = ROOT / "artifacts/teacher_joint_seed_modality_2026-12-01"


def _load_train():
    t = load_file(EXPORT / "train.safetensors")
    summary = json.loads((EXPORT / "summary.json").read_text())
    z0 = t["initial_latent"].float()
    emb = t["prompt_embedding"].float()
    z1 = t["optimized_latent"].float()
    train_rows = [r for r in summary.get("rows", []) if r.get("split") == "train"]
    if len(train_rows) != len(z0):
        raise RuntimeError(f"train row meta {len(train_rows)} != tensors {len(z0)}")
    return z0, emb, z1, train_rows


def _prompt_keys(train_rows, n: int) -> list[str]:
    return [str(train_rows[i]["prompt_id"]) for i in range(n)]


@torch.no_grad()
def mse(a, b) -> float:
    return float(torch.mean((a - b) ** 2))


def train_mapper(
    z0: torch.Tensor,
    emb: torch.Tensor,
    z1: torch.Tensor,
    *,
    epochs: int,
    lr: float,
    width: int,
    zero_init: bool,
    device: str,
) -> tuple[LatentMapper, list[float]]:
    cfg = MapperConfig(kind="m1", channels=4, text_dim=emb.shape[-1], width=width, depth=2, zero_init_output=zero_init)
    model = LatentMapper(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    hist = []
    z0d, embd, z1d = z0.to(device), emb.to(device), z1.to(device)
    gen = torch.Generator(device=device)
    gen.manual_seed(0)
    for step in range(epochs):
        model.train()
        loss, _metrics = model.loss(z0d, embd, z1d, generator=gen, step=step)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        hist.append(float(loss.detach().cpu()))
    return model, hist


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    device = "cpu"
    z0, emb, z1, meta = _load_train()
    n = len(z0)
    keys = _prompt_keys(meta, n)
    by_prompt: dict[str, list[int]] = defaultdict(list)
    for i, k in enumerate(keys):
        by_prompt[k].append(i)

    # Prefer prompts with ≥3 seeds
    multi = sorted(((k, idxs) for k, idxs in by_prompt.items() if len(idxs) >= 3), key=lambda x: -len(x[1]))
    if not multi:
        # fallback: synthetic groups of consecutive rows
        multi = [(f"block:{i}", list(range(i, i + 3))) for i in range(0, min(30, n - 2), 3)]

    # 1) Single-pair overfit (first index of top multi prompt)
    i0 = multi[0][1][0]
    t0 = time.time()
    model_of, hist_of = train_mapper(
        z0[i0 : i0 + 1], emb[i0 : i0 + 1], z1[i0 : i0 + 1],
        epochs=200, lr=3e-3, width=64, zero_init=False, device=device,
    )
    with torch.no_grad():
        pred = model_of.map(z0[i0 : i0 + 1].to(device), emb[i0 : i0 + 1].to(device), prior_mean=True).cpu()
    overfit = {
        "index": i0,
        "prompt_key": multi[0][0],
        "identity_mse": mse(z0[i0 : i0 + 1], z1[i0 : i0 + 1]),
        "final_train_mse": hist_of[-1],
        "pred_mse": mse(pred, z1[i0 : i0 + 1]),
        "epochs": 200,
        "wall_sec": time.time() - t0,
    }

    # 2) Leave-one-seed-out on up to 5 prompts with ≥3 seeds
    loo_runs = []
    for prompt_key, idxs in multi[:5]:
        hold = idxs[-1]
        train_idx = idxs[:-1]
        t1 = time.time()
        model, hist = train_mapper(
            z0[train_idx], emb[train_idx], z1[train_idx],
            epochs=80, lr=2e-3, width=64, zero_init=False, device=device,
        )
        with torch.no_grad():
            # train fit
            pred_tr = model.map(z0[train_idx].to(device), emb[train_idx].to(device), prior_mean=True).cpu()
            pred_ho = model.map(z0[hold : hold + 1].to(device), emb[hold : hold + 1].to(device), prior_mean=True).cpu()
        # also mean-Δ baseline from train seeds applied in z-space: z0_h + mean(z1-z0)_train
        mean_delta = (z1[train_idx] - z0[train_idx]).mean(dim=0, keepdim=True)
        mean_delta_pred = z0[hold : hold + 1] + mean_delta
        loo_runs.append({
            "prompt_key": prompt_key,
            "n_train_seeds": len(train_idx),
            "holdout_index": hold,
            "identity_hold_mse": mse(z0[hold : hold + 1], z1[hold : hold + 1]),
            "train_fit_mse": mse(pred_tr, z1[train_idx]),
            "holdout_mse": mse(pred_ho, z1[hold : hold + 1]),
            "mean_delta_hold_mse": mse(mean_delta_pred, z1[hold : hold + 1]),
            "hold_vs_identity_rel": (mse(z0[hold : hold + 1], z1[hold : hold + 1]) - mse(pred_ho, z1[hold : hold + 1]))
            / max(mse(z0[hold : hold + 1], z1[hold : hold + 1]), 1e-12),
            "wall_sec": time.time() - t1,
            "final_train_loss": hist[-1],
        })

    summary = {
        "schema": "teacher-joint-seed-modality-probe-v1",
        "ts": datetime.now(timezone.utc).isoformat(),
        "export": str(EXPORT.relative_to(ROOT)),
        "device": device,
        "n_train_rows": n,
        "n_prompts_with_ge3_seeds": len([1 for _, idxs in by_prompt.items() if len(idxs) >= 3]),
        "diagnosis_ref": "artifacts/teacher_residual_stats_2026-12-01/residual_stats.json",
        "overfit_single_pair": overfit,
        "leave_one_seed_out": loo_runs,
        "not_equal_cat_blip": True,
        "interpretation_hints": [
            "If overfit pred_mse << identity: capacity OK; failure is generalization/multi-modality.",
            "If LOO holdout_mse ≈ identity and mean_delta worse/equal: seed Δs do not transfer.",
        ],
    }
    out_path = OUT / "summary.json"
    out_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
