#!/usr/bin/env python3
"""One-shot stronger M1 probes on joint partial export (latent MSE only).

Compares identity validation MSE against M1 variants not covered by the width-16/32 sweep.
CPU/MPS only; not Equal-cat BLIP-VQA.
"""
from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
from safetensors.torch import load_file

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mapper_training import MapperTrainer, TrainingConfig  # noqa: E402
from production_mappers import MapperConfig  # noqa: E402

EXPORT = ROOT / "artifacts/mapper_export_expscale_partial_v1"
DEFAULT_OUT = ROOT / "artifacts/teacher_joint_m1_partial_2026-12-01"


def load_splits() -> tuple[tuple, tuple]:
    train = load_file(EXPORT / "train.safetensors")
    val = load_file(EXPORT / "validation.safetensors")
    tr = (train["initial_latent"].float(), train["prompt_embedding"].float(), train["optimized_latent"].float())
    va = (val["initial_latent"].float(), val["prompt_embedding"].float(), val["optimized_latent"].float())
    return tr, va


def identity_mse(data) -> float:
    z, _, y = data
    return float(torch.mean((z - y) ** 2))


def train_probe(label: str, model_config: MapperConfig, train, val, *, device: str, epochs: int) -> dict:
    train_config = TrainingConfig(batch_size=8, learning_rate=1e-3, seed=42)
    trainer = MapperTrainer(model_config, train_config, train, device=device, revision="teacher-joint-probe-v1", provenance={"export": str(EXPORT)})
    steps_per_epoch = (len(train[0]) + train_config.batch_size - 1) // train_config.batch_size
    best = {"val_mse": float("inf"), "epoch": -1, "step": 0}
    history = []
    t0 = time.time()
    for epoch in range(1, epochs + 1):
        for _ in range(steps_per_epoch):
            trainer.train_step()
        val_mse = trainer.evaluate_mse(val)
        history.append({"epoch": epoch, "step": trainer.step, "val_mse": val_mse})
        if val_mse < best["val_mse"]:
            best = {"val_mse": val_mse, "epoch": epoch, "step": trainer.step}
    identity = identity_mse(val)
    ckpt = DEFAULT_OUT / f"{label}_last.pt"
    trainer.save(ckpt, extra={"label": label})
    rel = (identity - best["val_mse"]) / max(identity, 1e-12)
    return {
        "label": label,
        "identity_val_mse": identity,
        "best_val_mse": best["val_mse"],
        "best_epoch": best["epoch"],
        "relative_improvement_vs_identity": rel,
        "epochs": epochs,
        "device": device,
        "wall_sec": time.time() - t0,
        "checkpoint": str(ckpt.relative_to(ROOT)),
        "model_config": model_config.__dict__,
        "history_tail": history[-3:],
    }


def main() -> None:
    device = "mps" if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available() else "cpu"
    train, val = load_splits()
    identity = identity_mse(val)
    epochs = 12
    trials = [
        ("m1_d2_w64_zinit", MapperConfig(kind="m1", channels=4, text_dim=1024, width=64, depth=2, zero_init_output=True)),
        ("m1_d3_w64_zinit", MapperConfig(kind="m1", channels=4, text_dim=1024, width=64, depth=3, zero_init_output=True)),
    ]
    runs = []
    for label, cfg in trials:
        print(f"training {label} on {device}", flush=True)
        runs.append(train_probe(label, cfg, train, val, device=device, epochs=epochs))
    summary = {
        "schema": "teacher-joint-m1-probe-v1",
        "ts": datetime.now(timezone.utc).isoformat(),
        "identity_val_mse": identity,
        "not_a_promotion": all(r["relative_improvement_vs_identity"] <= 0.01 for r in runs),
        "trials": runs,
    }
    out = DEFAULT_OUT / "stronger_probe_summary.json"
    out.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()