#!/usr/bin/env python3
"""One fix probe: ||Δ||-weighted MSE on normalized residual head (M1, zero-init).

Motivation: uniform MSE lets tiny-Δ pairs dominate gradients; upweight large corrections.
CPU only; not Equal-cat BLIP-VQA.
"""
from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import load_file

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mapper_training import TrainingConfig, runtime_metadata  # noqa: E402
from production_mappers import MapperConfig, create_mapper  # noqa: E402

EXPORT = ROOT / "artifacts/mapper_export_expscale_partial_v1"
STATS = ROOT / "artifacts/teacher_residual_stats_2026-12-01/residual_stats.json"
OUT = ROOT / "artifacts/teacher_joint_m1_delta_weight_2026-12-01"


def load_splits():
    train = load_file(EXPORT / "train.safetensors")
    val = load_file(EXPORT / "validation.safetensors")
    tr = (
        train["initial_latent"].float(),
        train["prompt_embedding"].float(),
        train["optimized_latent"].float(),
    )
    va = (
        val["initial_latent"].float(),
        val["prompt_embedding"].float(),
        val["optimized_latent"].float(),
    )
    return tr, va


def identity_mse(data) -> float:
    z, _, y = data
    return float(torch.mean((z - y) ** 2))


@torch.no_grad()
def eval_mse(model, data, batch_size: int, device: torch.device) -> float:
    model.eval()
    z, text, target = data
    total, n = 0.0, 0
    for start in range(0, len(z), batch_size):
        zb = z[start : start + batch_size].to(device)
        tb = text[start : start + batch_size].to(device)
        yb = target[start : start + batch_size].to(device)
        pred = model.map(zb, tb, generator=torch.Generator(device=device).manual_seed(1234))
        total += float((pred.cpu().double() - yb.cpu().double()).square().sum())
        n += yb.numel()
    return total / n


def train_delta_weighted(
    train,
    val,
    *,
    device: str,
    epochs: int,
    batch_size: int,
    lr: float,
) -> dict:
    z, text, target = train
    delta = target - z
    per_sample = delta.flatten(1).norm(dim=1)
    weights = (per_sample / per_sample.mean().clamp_min(1e-8)).square().clamp(max=25.0)

    cfg = MapperConfig(kind="m1", channels=4, text_dim=1024, width=64, depth=2, zero_init_output=True)
    tcfg = TrainingConfig(batch_size=batch_size, learning_rate=lr, seed=42)
    model = create_mapper(cfg, tcfg.seed).to(device)
    model.set_normalization(float(delta.mean()), max(float(delta.std(unbiased=False)), 1e-6))

    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    shuffle_rng = torch.Generator(device="cpu").manual_seed(tcfg.seed + 1)
    n = len(z)
    steps_per_epoch = (n + batch_size - 1) // batch_size
    best = {"val_mse": float("inf"), "epoch": -1}
    dev = torch.device(device)

    t0 = time.time()
    step = 0
    for epoch in range(1, epochs + 1):
        perm = torch.randperm(n, generator=shuffle_rng)
        for base in range(0, n, batch_size):
            idx = perm[base : base + batch_size]
            zb = z[idx].to(dev)
            tb = text[idx].to(dev)
            yb = target[idx].to(dev)
            wb = weights[idx].to(dev)
            model.train()
            opt.zero_grad(set_to_none=True)
            raw_delta = yb - zb
            norm_delta = (raw_delta - model.delta_mean) / model.delta_std
            pred = model.net(zb, tb, None, None)
            per_el = (pred - norm_delta).square().mean(dim=(1, 2, 3))
            loss = (per_el * wb).mean()
            if not torch.isfinite(loss):
                raise FloatingPointError("nonfinite loss")
            loss.backward()
            opt.step()
            step += 1
        val_mse = eval_mse(model, val, batch_size, dev)
        if val_mse < best["val_mse"]:
            best = {"val_mse": val_mse, "epoch": epoch, "step": step}

    identity = identity_mse(val)
    rel = (identity - best["val_mse"]) / max(identity, 1e-12)
    ckpt = OUT / "m1_delta_weight_w64_d2_last.pt"
    OUT.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "format_version": 1,
            "model_config": cfg.__dict__,
            "training_config": tcfg.__dict__,
            "model": model.state_dict(),
            "metadata": {
                "fix": "delta_norm_weighted_mse",
                "runtime": runtime_metadata(dev),
            },
        },
        ckpt,
    )
    return {
        "label": "m1_delta_weight_w64_d2",
        "fix": "per-sample weight = (||Δ||/mean||Δ||)^2, clamp 25, zero-init M1 w64 d2",
        "identity_val_mse": identity,
        "best_val_mse": best["val_mse"],
        "best_epoch": best["epoch"],
        "relative_improvement_vs_identity": rel,
        "epochs": epochs,
        "device": device,
        "wall_sec": time.time() - t0,
        "checkpoint": str(ckpt.relative_to(ROOT)),
        "residual_stats_path": str(STATS.relative_to(ROOT)) if STATS.is_file() else None,
    }


def main() -> None:
    device = "cpu"
    train, val = load_splits()
    result = train_delta_weighted(train, val, device=device, epochs=16, batch_size=8, lr=1e-3)
    summary = {
        "schema": "teacher-joint-m1-delta-weight-probe-v1",
        "ts": datetime.now(timezone.utc).isoformat(),
        "not_a_promotion": result["relative_improvement_vs_identity"] <= 0.01,
        "trial": result,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()