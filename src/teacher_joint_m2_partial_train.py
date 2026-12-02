#!/usr/bin/env python3
"""Train prompt-conditioned M2 (CVAE) mappers on joint partial teacher export.

Loads `artifacts/mapper_export_expscale_partial_v1` (720/151 tensor rows).
Reports validation latent MSE only — not Equal-cat BLIP-VQA.

Use `--smoke` for a CPU-friendly subset run; default device is CPU to avoid
contending with local MPS ReNO jobs.
"""
from __future__ import annotations

import argparse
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
DEFAULT_OUT = ROOT / "artifacts/teacher_joint_m2_partial_2026-12-01"


def load_splits() -> tuple[tuple, tuple]:
    train = load_file(EXPORT / "train.safetensors")
    val = load_file(EXPORT / "validation.safetensors")
    tr = (train["initial_latent"].float(), train["prompt_embedding"].float(), train["optimized_latent"].float())
    va = (val["initial_latent"].float(), val["prompt_embedding"].float(), val["optimized_latent"].float())
    return tr, va


def subset_rows(data: tuple, n: int) -> tuple:
    if n <= 0 or n >= len(data[0]):
        return data
    return tuple(x[:n].clone() for x in data)


def identity_mse(data) -> float:
    z, _, y = data
    return float(torch.mean((z - y) ** 2))


def train_trial(
    label: str,
    model_config: MapperConfig,
    train,
    val,
    *,
    device: str,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    eval_prior_mean: bool,
    out_dir: Path = DEFAULT_OUT,
) -> dict:
    train_config = TrainingConfig(batch_size=batch_size, learning_rate=learning_rate, seed=42)
    trainer = MapperTrainer(
        model_config,
        train_config,
        train,
        device=device,
        revision="teacher-joint-m2-partial-v1",
        provenance={"export": str(EXPORT), "schema": "mapper-partial-teacher-export-v1"},
    )
    steps_per_epoch = max(1, (len(train[0]) + batch_size - 1) // batch_size)
    best = {"val_mse": float("inf"), "epoch": -1, "step": 0}
    history = []
    t0 = time.time()
    for epoch in range(1, epochs + 1):
        last_metrics = None
        for _ in range(steps_per_epoch):
            last_metrics = trainer.train_step()
        val_mse = trainer.evaluate_mse(val, prior_mean=eval_prior_mean)
        row = {
            "epoch": epoch,
            "step": trainer.step,
            "val_mse": val_mse,
            "train_loss_last": last_metrics["loss"] if last_metrics else None,
            "reconstruction": last_metrics.get("reconstruction") if last_metrics else None,
            "kl": last_metrics.get("kl") if last_metrics else None,
        }
        history.append(row)
        if val_mse < best["val_mse"]:
            best = {"val_mse": val_mse, "epoch": epoch, "step": trainer.step}
            best_path = Path(out_dir) / f"{label}_best.pt"
            Path(out_dir).mkdir(parents=True, exist_ok=True)
            trainer.save(best_path, extra={"label": label, "best_epoch": epoch, "val_mse": val_mse})
        print(
            f"[{label}] epoch={epoch}/{epochs} val_mse={val_mse:.6f} "
            f"best={best['val_mse']:.6f}@ep{best['epoch']} "
            f"loss={row['train_loss_last']}",
            flush=True,
        )
        # Heartbeat file so watchers can detect stalls without scraping stdout.
        (Path(out_dir) / "heartbeat.json").write_text(
            json.dumps(
                {
                    "label": label,
                    "epoch": epoch,
                    "best": best,
                    "ts": datetime.now(timezone.utc).isoformat(),
                },
                indent=2,
            )
            + "\n"
        )
    identity = identity_mse(val)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt = out_dir / f"{label}_last.pt"
    trainer.save(ckpt, extra={"label": label, "eval_prior_mean": eval_prior_mean})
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
        "checkpoint": str(ckpt.resolve().relative_to(ROOT) if ckpt.resolve().is_relative_to(ROOT) else ckpt),
        "eval_prior_mean": eval_prior_mean,
        "model_config": model_config.__dict__,
        "training_config": train_config.__dict__,
        "history_tail": history[-5:],
    }


def default_trials(smoke: bool) -> list[tuple[str, MapperConfig]]:
    width = 32 if smoke else 128
    base = dict(kind="m2", channels=4, text_dim=1024, width=width, latent_dim=16, depth=2, zero_init_output=True)
    trials = [
        (
            "m2_w32_ld16_zinit" if smoke else "m2_w128_ld16_zinit",
            MapperConfig(**base, beta_kl=0.001, kl_warmup_steps=100 if smoke else 500),
        ),
        (
            "m2_w32_ld16_beta01",
            MapperConfig(**{**base, "beta_kl": 0.01, "kl_warmup_steps": 100 if smoke else 500}),
        ),
    ]
    if not smoke:
        trials.append(
            (
                "m2_w128_ld32_zinit",
                MapperConfig(
                    **{**base, "width": 128, "latent_dim": 32, "beta_kl": 0.001, "kl_warmup_steps": 500}
                ),
            )
        )
    return trials


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu", help="cpu preferred while MPS runs ReNO")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--max-train", type=int, default=None, help="cap train rows for smoke")
    parser.add_argument("--max-val", type=int, default=None, help="cap val rows for smoke")
    parser.add_argument("--smoke", action="store_true", help="short CPU subset; not research evidence")
    parser.add_argument("--prior-sample", action="store_true", help="evaluate with stochastic M2 prior (default: prior_mean)")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    if args.device == "mps":
        if not (getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()):
            raise SystemExit("MPS requested but unavailable")
    elif args.device != "cpu" and not torch.cuda.is_available():
        raise SystemExit(f"device {args.device} unavailable")

    smoke = args.smoke
    epochs = args.epochs if args.epochs is not None else (4 if smoke else 40)
    batch_size = args.batch_size if args.batch_size is not None else (8 if smoke else 16)
    max_train = args.max_train if args.max_train is not None else (256 if smoke else 0)
    max_val = args.max_val if args.max_val is not None else (0 if smoke else 0)

    train, val = load_splits()
    if max_train:
        train = subset_rows(train, max_train)
    if max_val:
        val = subset_rows(val, max_val)

    identity_full = identity_mse(load_splits()[1])
    identity = identity_mse(val)
    eval_prior_mean = not args.prior_sample

    runs = []
    for label, cfg in default_trials(smoke):
        print(f"training {label} on {args.device} ({len(train[0])} train / {len(val[0])} val, {epochs} ep)", flush=True)
        runs.append(
            train_trial(
                label,
                cfg,
                train,
                val,
                device=args.device,
                epochs=epochs,
                batch_size=batch_size,
                learning_rate=args.learning_rate,
                eval_prior_mean=eval_prior_mean,
                out_dir=args.out,
            )
        )

    summary = {
        "schema": "teacher-joint-m2-partial-v1",
        "ts": datetime.now(timezone.utc).isoformat(),
        "smoke": smoke,
        "not_equal_cat_blip": True,
        "export": str(EXPORT.relative_to(ROOT)),
        "identity_val_mse_full_export": identity_full,
        "identity_val_mse_used": identity,
        "n_train": len(train[0]),
        "n_val": len(val[0]),
        "not_a_promotion": all(r["relative_improvement_vs_identity"] <= 0.01 for r in runs),
        "trials": runs,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / ("smoke_summary.json" if smoke else "summary.json")
    path.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()