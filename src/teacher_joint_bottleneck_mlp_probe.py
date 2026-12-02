#!/usr/bin/env python3
"""Bottleneck-MLP residual probe on joint teacher export (CPU).

Capacity checks showed FiLM M1 barely memorizes one pair while a bottleneck MLP
reaches ~1e-5 Δ MSE. This trains the MLP on the full 720/151 split and reports
latent MSE vs identity. Not Equal-cat BLIP-VQA.
"""
from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file

ROOT = Path(__file__).resolve().parents[1]
EXPORT = ROOT / "artifacts/mapper_export_expscale_partial_v1"
OUT = ROOT / "artifacts/teacher_joint_bottleneck_mlp_2026-12-01"


class BottleneckResidualMLP(nn.Module):
    def __init__(self, latent_numel: int, text_dim: int, width: int = 512):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_numel + text_dim, width),
            nn.GELU(),
            nn.Linear(width, width),
            nn.GELU(),
            nn.Linear(width, latent_numel),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, z: torch.Tensor, text: torch.Tensor) -> torch.Tensor:
        # z: [B,C,H,W] → residual in same shape; start near identity via zero-init.
        b = z.shape[0]
        delta = self.net(torch.cat([z.flatten(1), text], dim=1)).view_as(z)
        return z + delta


@torch.no_grad()
def eval_mse(model, z0, emb, z1, *, device, batch=32) -> float:
    model.eval()
    total = 0.0
    n = 0
    for i in range(0, len(z0), batch):
        zb = z0[i : i + batch].to(device)
        eb = emb[i : i + batch].to(device)
        yb = z1[i : i + batch].to(device)
        pred = model(zb, eb)
        total += float(torch.sum((pred - yb) ** 2))
        n += pred.numel()
    return total / max(n, 1)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    device = "cpu"
    train = load_file(EXPORT / "train.safetensors")
    val = load_file(EXPORT / "validation.safetensors")
    tr_z0, tr_e, tr_z1 = train["initial_latent"].float(), train["prompt_embedding"].float(), train["optimized_latent"].float()
    va_z0, va_e, va_z1 = val["initial_latent"].float(), val["prompt_embedding"].float(), val["optimized_latent"].float()
    identity_tr = float(torch.mean((tr_z0 - tr_z1) ** 2))
    identity_va = float(torch.mean((va_z0 - va_z1) ** 2))

    model = BottleneckResidualMLP(tr_z0[0].numel(), tr_e.shape[-1], width=512).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    epochs = 8
    batch = 16
    history = []
    t0 = time.time()
    best = {"val_mse": float("inf"), "epoch": -1}
    for epoch in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(len(tr_z0))
        losses = []
        for i in range(0, len(tr_z0), batch):
            idx = perm[i : i + batch]
            z0 = tr_z0[idx].to(device)
            emb = tr_e[idx].to(device)
            z1 = tr_z1[idx].to(device)
            pred = model(z0, emb)
            loss = F.mse_loss(pred, z1)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            losses.append(float(loss.detach()))
        tr_mse = eval_mse(model, tr_z0, tr_e, tr_z1, device=device)
        va_mse = eval_mse(model, va_z0, va_e, va_z1, device=device)
        row = {
            "epoch": epoch,
            "train_batch_loss_mean": sum(losses) / max(len(losses), 1),
            "train_mse": tr_mse,
            "val_mse": va_mse,
            "val_vs_identity_rel": (identity_va - va_mse) / max(identity_va, 1e-12),
        }
        history.append(row)
        print(json.dumps(row), flush=True)
        if va_mse < best["val_mse"]:
            best = {"val_mse": va_mse, "epoch": epoch}
            torch.save({"model": model.state_dict(), "epoch": epoch}, OUT / "best.pt")

    summary = {
        "schema": "teacher-joint-bottleneck-mlp-probe-v1",
        "ts": datetime.now(timezone.utc).isoformat(),
        "export": str(EXPORT.relative_to(ROOT)),
        "device": device,
        "epochs": epochs,
        "width": 512,
        "identity_train_mse": identity_tr,
        "identity_val_mse": identity_va,
        "best": best,
        "best_val_vs_identity_rel": (identity_va - best["val_mse"]) / max(identity_va, 1e-12),
        "history": history,
        "wall_sec": time.time() - t0,
        "not_a_promotion": best["val_mse"] >= identity_va * 0.99,
        "not_equal_cat_blip": True,
        "rationale": "FiLM M1 fails single-pair memorize; MLP succeeds — test whether MLP residual generalizes on joint export.",
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({k: summary[k] for k in summary if k != "history"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
