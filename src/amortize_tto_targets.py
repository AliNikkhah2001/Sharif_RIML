#!/usr/bin/env python3
"""Train a residual mapper on short-TTO (z0 -> z_best) pairs.

The watcher retrains when the number of ``*_latents.pt`` files grows. With
fewer than 4 pairs the val set is the train set (in-sample). At 4 or more,
the last ``n // 4`` pairs in filename order are a temporal holdout: they are
the prompts TTO saved latest, and they are not in the training loss.
"""
from __future__ import annotations

import argparse
import json
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
CODE_VERSION = "amortize-tto-targets-v2"
HOLDOUT_MIN_PAIRS = 4
EARLY_STOP_PATIENCE = 20


class ConvResidualHyperNoise(nn.Module):
    def __init__(self, channels=4, width=64):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Conv2d(channels, width, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(width, width, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(width, channels, 3, padding=1),
        )
        nn.init.zeros_(self.enc[-1].weight)
        nn.init.zeros_(self.enc[-1].bias)

    def forward(self, z):
        return z + self.enc(z)


def load_pair_records(img_dir: Path) -> list[dict]:
    rows = []
    for path in sorted(img_dir.glob("*_latents.pt")):
        if ".partial." in path.name or not path.name.endswith("_latents.pt"):
            continue
        payload = torch.load(path, map_location="cpu", weights_only=False)
        z0 = payload["z0"].float().cpu()
        z1 = payload["z_best"].float().cpu()
        if z0.ndim != 4 or z1.shape != z0.shape:
            raise ValueError(f"{path.name} latent shape {tuple(z0.shape)} vs {tuple(z1.shape)}")
        rows.append(
            {
                "stem": path.name[: -len("_latents.pt")],
                "prompt_id": payload.get("prompt_id"),
                "text": payload.get("prompt"),
                "z0": z0,
                "z1": z1,
            }
        )
    return rows


def split_records(rows: list[dict]) -> tuple[list[dict], list[dict], str]:
    """In-sample below 4 pairs. Later pairs are the holdout at 4 or above."""
    n = len(rows)
    if n < HOLDOUT_MIN_PAIRS:
        return list(rows), list(rows), "in_sample"
    n_val = max(1, n // 4)
    train = list(rows[:-n_val])
    val = list(rows[-n_val:])
    train_stems = {row["stem"] for row in train}
    val_stems = {row["stem"] for row in val}
    if train_stems & val_stems or not val:
        raise RuntimeError("temporal holdout overlap")
    return train, val, "held_out_temporal"


def _stack(rows: list[dict], key: str) -> torch.Tensor:
    return torch.cat([row[key] for row in rows], 0)


def _pair_metrics(model: nn.Module, rows: list[dict]) -> list[dict]:
    model.eval()
    metrics = []
    with torch.no_grad():
        for row in rows:
            pred = model(row["z0"])
            identity = float(torch.mean((row["z0"] - row["z1"]) ** 2))
            pred_mse = float(torch.mean((pred - row["z1"]) ** 2))
            metrics.append(
                {
                    "stem": row["stem"],
                    "prompt_id": row["prompt_id"],
                    "identity_mse": identity,
                    "amortized_mse": pred_mse,
                    "beats_identity": pred_mse < identity,
                    "relative_improvement": (identity - pred_mse) / max(identity, 1e-12),
                }
            )
    return metrics


def _mean_mse(model: nn.Module, rows: list[dict]) -> float:
    if not rows:
        return float("nan")
    model.eval()
    with torch.no_grad():
        pred = model(_stack(rows, "z0"))
        target = _stack(rows, "z1")
        return float(torch.mean((pred - target) ** 2))


def train_once(rows: list[dict], out: Path, epochs: int = 80) -> dict:
    if not rows:
        raise ValueError("no pairs")
    out.mkdir(parents=True, exist_ok=True)
    train_rows, val_rows, split_mode = split_records(rows)
    device = torch.device("cpu")
    torch.manual_seed(0)
    z0_tr = _stack(train_rows, "z0")
    z1_tr = _stack(train_rows, "z1")
    identity = float(torch.mean((_stack(val_rows, "z0") - _stack(val_rows, "z1")) ** 2))
    model = ConvResidualHyperNoise(width=64).to(device)
    if next(model.parameters()).device.type != "cpu":
        raise RuntimeError("amortize training must stay on CPU while short TTO holds MPS")
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    generator = torch.Generator().manual_seed(0)
    loader = DataLoader(
        TensorDataset(z0_tr, z1_tr),
        batch_size=min(8, len(train_rows)),
        shuffle=True,
        generator=generator,
        num_workers=0,
    )
    hist = []
    best = {"val_mse": float("inf"), "epoch": -1}
    best_state = None
    stall = 0
    patience = EARLY_STOP_PATIENCE if split_mode != "in_sample" else epochs
    for epoch in range(1, epochs + 1):
        model.train()
        total = 0.0
        seen = 0
        for batch_z, batch_y in loader:
            pred = model(batch_z)
            loss = torch.mean((pred - batch_y) ** 2) + 1e-3 * torch.mean((pred - batch_z) ** 2)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += float(loss.item()) * len(batch_z)
            seen += len(batch_z)
        val_mse = _mean_mse(model, val_rows)
        hist.append({"epoch": epoch, "train_loss": total / max(seen, 1), "val_mse": val_mse})
        checkpoint = {
            "epoch": epoch,
            "model_state": model.state_dict(),
            "val_mse": val_mse,
            "identity_val_mse": identity,
            "n_pairs": len(rows),
            "split": split_mode,
            "code_version": CODE_VERSION,
        }
        torch.save(checkpoint, out / "last.pt")
        if val_mse < best["val_mse"]:
            best = {"val_mse": val_mse, "epoch": epoch}
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            torch.save(checkpoint, out / "best.pt")
            stall = 0
        else:
            stall += 1
        if stall >= patience:
            break
    if best_state is None:
        raise RuntimeError("training produced no checkpoint")
    model.load_state_dict(best_state)
    train_mse = _mean_mse(model, train_rows)
    summary = {
        "schema": "amortize-tto-targets-v1",
        "code_version": CODE_VERSION,
        "ts": datetime.now(timezone.utc).isoformat(),
        "device": "cpu",
        "n_pairs": len(rows),
        "n_train": len(train_rows),
        "n_val": len(val_rows),
        "split": split_mode,
        "in_sample": split_mode == "in_sample",
        "train_stems": [row["stem"] for row in train_rows],
        "val_stems": [row["stem"] for row in val_rows],
        "train_prompt_ids": [row["prompt_id"] for row in train_rows],
        "val_prompt_ids": [row["prompt_id"] for row in val_rows],
        "identity_val_mse": identity,
        "best_val_mse": best["val_mse"],
        "best_epoch": best["epoch"],
        "train_mse_at_best": train_mse,
        "beats_identity": best["val_mse"] < identity,
        "relative_improvement": (identity - best["val_mse"]) / max(identity, 1e-12),
        "early_stop_patience": patience if split_mode != "in_sample" else None,
        "epochs_ran": hist[-1]["epoch"] if hist else 0,
        "val_pairs": _pair_metrics(model, val_rows),
        "history": hist[-20:],
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    trend = {key: value for key, value in summary.items() if key != "history"}
    with (out / "trend.jsonl").open("a") as handle:
        handle.write(json.dumps(trend) + "\n")
    return summary


def _archive_pre_v2(out: Path) -> None:
    path = out / "summary.json"
    if not path.is_file():
        return
    previous = json.loads(path.read_text())
    if previous.get("code_version") == CODE_VERSION:
        return
    archived = {key: value for key, value in previous.items() if key != "history"}
    archived["archived_reason"] = "pre_v2_in_sample"
    with (out / "trend.jsonl").open("a") as handle:
        handle.write(json.dumps(archived) + "\n")
    best = out / "best.pt"
    kept = out / "best_pre_v2.pt"
    if best.is_file() and not kept.is_file():
        shutil.copy2(best, kept)


def _summary_current(out: Path, n_pairs: int) -> bool:
    path = out / "summary.json"
    if not path.is_file():
        return False
    summary = json.loads(path.read_text())
    return summary.get("code_version") == CODE_VERSION and summary.get("n_pairs") == n_pairs


def self_check() -> None:
    import tempfile

    generator = torch.Generator().manual_seed(0)
    rows = []
    for index in range(8):
        z0 = torch.randn(1, 4, 8, 8, generator=generator)
        rows.append(
            {
                "stem": f"{index:02d}",
                "prompt_id": f"p{index}",
                "text": "t",
                "z0": z0,
                "z1": z0 + 0.01,
            }
        )
    train_rows, val_rows, mode = split_records(rows[:3])
    if mode != "in_sample" or len(train_rows) != 3 or len(val_rows) != 3:
        raise AssertionError("n<4 must stay in-sample")
    train_rows, val_rows, mode = split_records(rows)
    if mode != "held_out_temporal" or len(train_rows) != 6 or len(val_rows) != 2:
        raise AssertionError(f"n=8 split failed: {mode} {len(train_rows)} {len(val_rows)}")
    if [row["stem"] for row in val_rows] != ["06", "07"]:
        raise AssertionError("n=8 holdout must be the last two stems")
    if {row["stem"] for row in train_rows} & {row["stem"] for row in val_rows}:
        raise AssertionError("holdout leaked into train")
    with tempfile.TemporaryDirectory() as tmp:
        summary = train_once(rows[:4], Path(tmp), epochs=3)
    if summary["split"] != "held_out_temporal" or summary["n_train"] != 3 or summary["n_val"] != 1:
        raise AssertionError(summary)
    if summary["val_stems"] != ["03"] or summary["code_version"] != CODE_VERSION:
        raise AssertionError(summary)
    if summary["device"] != "cpu":
        raise AssertionError(summary["device"])
    print(json.dumps({"self_check": "ok", "split": summary["split"], "n_val": summary["n_val"]}), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--watch-dir", type=Path, default=ROOT / "artifacts/short_tto_mps_v1/images")
    parser.add_argument("--out", type=Path, default=ROOT / "artifacts/amortize_tto_v1")
    parser.add_argument("--min-pairs", type=int, default=2)
    parser.add_argument("--poll-sec", type=int, default=180)
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--self-check", action="store_true")
    args = parser.parse_args()
    if args.self_check:
        self_check()
        return

    last_n = -1
    while True:
        rows = load_pair_records(args.watch_dir)
        n_pairs = len(rows)
        print(f"{datetime.now(timezone.utc).isoformat()} pairs={n_pairs}", flush=True)
        if n_pairs >= args.min_pairs and n_pairs != last_n and not _summary_current(args.out, n_pairs):
            print(f"training on {n_pairs} pairs", flush=True)
            _archive_pre_v2(args.out)
            summary = train_once(rows, args.out)
            print(json.dumps({key: summary[key] for key in summary if key not in ("history", "val_pairs")}, indent=2), flush=True)
            last_n = n_pairs
        elif n_pairs >= args.min_pairs:
            last_n = n_pairs
        if args.once:
            break
        summary_path = args.watch_dir.parent / "summary.json"
        if summary_path.exists() and n_pairs >= args.min_pairs and n_pairs == last_n:
            print("tto_complete_and_amortized", flush=True)
            break
        time.sleep(args.poll_sec)


if __name__ == "__main__":
    main()
