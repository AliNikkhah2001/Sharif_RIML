#!/usr/bin/env python3
"""Retrain M3 with finite terminal SNR + x0 clamp; reject broken val MSE.

Uses artifacts/mapper_export_expscale_partial_v1/{train,validation}.safetensors.
Does not touch held-out images until validation MSE clears the identity gate.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
from safetensors.torch import load_file

ROOT = Path(__file__).resolve().parents[1]
import sys

sys.path.insert(0, str(ROOT / "src"))

from mapper_training import MapperTrainer, TrainingConfig  # noqa: E402
from production_mappers import MapperConfig  # noqa: E402

DATA = ROOT / "artifacts/mapper_export_expscale_partial_v1"


def _device(prefer: str | None) -> str:
    if prefer:
        return prefer
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default=None)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--width", type=int, default=64)
    ap.add_argument("--depth", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--diffusion-steps", type=int, default=100)
    ap.add_argument("--sample-steps", type=int, default=20)
    ap.add_argument("--x0-weight", type=float, default=1.0,
                    help="Weight on predicted-x0 vs true normalized delta (0 = epsilon-only)")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--identity-gate-mult", type=float, default=5.0,
                    help="Reject best ckpt unless val MSE <= mult * identity MSE")
    args = ap.parse_args()

    device = _device(args.device)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = ROOT / f"artifacts/m3_retrain_fixed_{stamp}"
    out.mkdir(parents=True, exist_ok=False)
    print(f"device={device} out={out}", flush=True)

    train = load_file(DATA / "train.safetensors")
    val = load_file(DATA / "validation.safetensors")
    train_data = (train["initial_latent"], train["prompt_embedding"], train["optimized_latent"])
    val_data = (val["initial_latent"], val["prompt_embedding"], val["optimized_latent"])
    print(f"train={len(train_data[0])} val={len(val_data[0])}", flush=True)

    model_cfg = MapperConfig(
        kind="m3",
        channels=4,
        text_dim=1024,
        width=args.width,
        depth=args.depth,
        diffusion_steps=args.diffusion_steps,
        latent_dim=16,
        x0_weight=args.x0_weight,
    )
    train_cfg = TrainingConfig(batch_size=args.batch_size, learning_rate=args.lr, seed=args.seed)
    trainer = MapperTrainer(
        model_cfg,
        train_cfg,
        train_data,
        device=device,
        revision="m3-retrain-fixed",
        provenance={"kind": "real_teacher_export_supplier_declared", "data": str(DATA)},
    )
    print(
        f"alpha_bar[0]={float(trainer.model.alpha_bar[0]):.6g} "
        f"alpha_bar[-1]={float(trainer.model.alpha_bar[-1]):.6g}",
        flush=True,
    )

    z, _, target = val_data
    identity = float((z.double() - target.double()).square().mean())
    gate = args.identity_gate_mult * identity
    print(f"identity_val_mse={identity:.6g} gate<={gate:.6g}", flush=True)

    history = []
    best = math.inf
    best_path = out / "best.pt"
    t0 = time.monotonic()
    while trainer.epoch < args.epochs:
        losses = []
        epoch_before = trainer.epoch
        while trainer.epoch == epoch_before:
            metrics = trainer.train_step()
            losses.append(metrics["loss"])
        val_mse = trainer.evaluate_mse(
            val_data, seed=1234, sample_steps=args.sample_steps, prior_mean=False
        )
        row = {
            "epoch": trainer.epoch,
            "step": trainer.step,
            "train_loss_batch_mean": sum(losses) / max(1, len(losses)),
            "validation_mse": val_mse,
            "identity_validation_mse": identity,
            "elapsed_seconds": time.monotonic() - t0,
        }
        history.append(row)
        print(json.dumps({"validation": row}), flush=True)
        if val_mse < best:
            best = val_mse
            trainer.save(best_path)
            print(json.dumps({"new_best": best}), flush=True)
        trainer.save(out / "last.pt")
        (out / "metrics.json").write_text(
            json.dumps(
                {
                    "best_validation_mse": best if math.isfinite(best) else None,
                    "identity_validation_mse": identity,
                    "gate": gate,
                    "passed_gate": bool(math.isfinite(best) and best <= gate),
                    "epochs": history,
                    "config": {
                        "model": model_cfg.__dict__,
                        "training": train_cfg.__dict__,
                        "sample_steps": args.sample_steps,
                        "device": device,
                    },
                    "fixes": [
                        "alpha_bar.clamp(min=1e-3)",
                        "x0.clamp(-20,20) during DDIM",
                    ],
                },
                indent=2,
            )
            + "\n"
        )

    passed = math.isfinite(best) and best <= gate
    summary = {
        "schema": "m3-retrain-fixed-v1",
        "out": str(out),
        "best_validation_mse": best,
        "identity_validation_mse": identity,
        "gate": gate,
        "passed_gate": passed,
        "elapsed_seconds": time.monotonic() - t0,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)
    if not passed:
        raise SystemExit(
            f"M3 best val MSE {best:.6g} failed gate {gate:.6g}; not promoting for held-out gen"
        )


if __name__ == "__main__":
    main()
