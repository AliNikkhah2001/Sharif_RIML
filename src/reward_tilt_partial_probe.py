#!/usr/bin/env python3
"""Reward-tilted residual probes on the partial expscale teacher export.

Prior FiLM HyperNoise runs minimized uniform latent MSE and stayed within a
fraction of a percent of identity. This probe keeps that uniform FiLM run as a
control on the new 720/151 export, then tries two conditionings that those runs
did not:

- weight each pair by how much the ReNO trace reduced weighted reward loss
- generate the residual's depthwise and 1x1 kernels from the text embedding

CPU only. Not a held-out VQA result and not a promotion checkpoint.
"""
from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset
from safetensors.torch import load_file

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hypernoise_residual import ConvResidualHyperNoise  # noqa: E402


SHARDS = (
    ROOT / "artifacts/kaggle_teacher_expscale0_primary_dl/teacher-expscale-shard-0-of-2/dataset",
    ROOT / "artifacts/kaggle_teacher_expscale1_primary_dl/teacher-expscale-shard-1-of-2/dataset",
)
EXPORT = ROOT / "artifacts/mapper_export_expscale_partial_v1"
OUT = ROOT / "artifacts/reward_tilt_partial_v1"


class TextKernelResidual(nn.Module):
    """Text shifts an identity depthwise kernel and an identity 1x1 mix.

    A product of two zero matrices has no gradient, so the text layers are the
    deltas on top of fixed identity kernels. At initialization the residual is
    exactly zero and both text layers still receive a gradient.
    """

    def __init__(self, text_dim: int = 1024, channels: int = 4):
        super().__init__()
        self.channels = channels
        self.text_dim = text_dim
        self.dw = nn.Linear(text_dim, channels * 9)
        self.mix = nn.Linear(text_dim, channels * channels)
        nn.init.zeros_(self.dw.weight)
        nn.init.zeros_(self.dw.bias)
        nn.init.zeros_(self.mix.weight)
        nn.init.zeros_(self.mix.bias)

    def forward(self, z: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        if z.ndim != 4 or z.shape[1] != self.channels:
            raise ValueError(f"expected z [B,{self.channels},H,W]")
        if cond.ndim != 2 or cond.shape[0] != z.shape[0] or cond.shape[1] != self.text_dim:
            raise ValueError(f"expected cond [B,{self.text_dim}]")
        batch, channels, height, width = z.shape
        eye_dw = z.new_zeros(channels, 9)
        eye_dw[:, 4] = 1
        kernel = (eye_dw.unsqueeze(0) + self.dw(cond).view(batch, channels, 9)).reshape(batch * channels, 1, 3, 3)
        filtered = F.conv2d(
            z.reshape(1, batch * channels, height, width), kernel, padding=1, groups=batch * channels
        ).reshape(batch, channels, height, width)
        eye = torch.eye(channels, device=z.device, dtype=z.dtype).unsqueeze(0)
        mix = eye + self.mix(cond).view(batch, channels, channels)
        mixed = torch.einsum("boi,bihw->bohw", mix, filtered)
        return z + (mixed - z)


def _lift_from_record(path: Path) -> dict:
    payload = json.loads(path.read_text())["payload"]
    teacher = payload["teacher"]
    trace = teacher["trace"]
    start = trace[0]["weighted_reward_loss"]
    best = trace[teacher["best_index"]]["weighted_reward_loss"]
    row = payload["record"]
    return {
        "prompt_id": row["prompt_id"],
        "seed": str(row["seed"]),
        "prompt": row["prompt"],
        "loss_start": float(start),
        "loss_best": float(best),
        "lift": float(start) - float(best),
    }


def load_lifts() -> dict[tuple[str, str], dict]:
    found = {}
    for root in SHARDS:
        pairs = root / "pairs"
        files = sorted(pairs.glob("*/record.json"))
        print(f"scanning {len(files)} records under {root.parent.name}", flush=True)
        for i, path in enumerate(files, start=1):
            row = _lift_from_record(path)
            key = (row["prompt_id"], row["seed"])
            if key in found:
                raise ValueError(f"duplicate pair {key}")
            found[key] = row
            if i % 200 == 0:
                print(f"  {i}/{len(files)}", flush=True)
    return found


def aligned_split(name: str, rows: list[dict], lifts: dict[tuple[str, str], dict]) -> dict:
    tensors = load_file(EXPORT / f"{name}.safetensors")
    z = tensors["initial_latent"].float()
    e = tensors["prompt_embedding"].float()
    y = tensors["optimized_latent"].float()
    if len(rows) != z.shape[0]:
        raise ValueError(f"{name} rows {len(rows)} != latents {z.shape[0]}")
    lift = []
    for row in rows:
        key = (row["prompt_id"], str(row["seed"]))
        if key not in lifts:
            raise ValueError(f"missing reward trace for {key}")
        lift.append(lifts[key]["lift"])
    return {
        "z": z,
        "e": e,
        "y": y,
        "lift": torch.tensor(lift, dtype=torch.float32),
        "category": [row["category"] for row in rows],
    }


def per_sample_mse(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return (pred - target).float().pow(2).mean(dim=(1, 2, 3))


@torch.no_grad()
def eval_mse(model: nn.Module, z: torch.Tensor, e: torch.Tensor, y: torch.Tensor) -> float:
    model.eval()
    return float(per_sample_mse(model(z, e), y).mean())


def train_one(
    name: str,
    model: nn.Module,
    train: dict,
    val: dict,
    weights: torch.Tensor,
    epochs: int,
) -> dict:
    out = OUT / name
    out.mkdir(parents=True, exist_ok=True)
    identity = float(per_sample_mse(val["z"], val["y"]).mean())
    init_mse = eval_mse(model, val["z"], val["e"], val["y"])
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    loader = DataLoader(
        TensorDataset(train["z"], train["e"], train["y"], weights.float()),
        batch_size=32,
        shuffle=True,
    )
    history = []
    best = {"val_mse": float("inf"), "epoch": -1}
    t0 = time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        total = 0.0
        seen = 0
        for zb, eb, yb, wb in loader:
            pred = model(zb, eb)
            per = per_sample_mse(pred, yb)
            loss = (per * wb).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += float(loss.detach()) * zb.shape[0]
            seen += zb.shape[0]
        val_mse = eval_mse(model, val["z"], val["e"], val["y"])
        history.append({"epoch": epoch, "train_loss": total / max(seen, 1), "val_mse": val_mse})
        ckpt = {
            "epoch": epoch,
            "model_state": model.state_dict(),
            "val_mse": val_mse,
            "identity_val_mse": identity,
        }
        torch.save(ckpt, out / "last.pt")
        if val_mse < best["val_mse"]:
            best = {"val_mse": val_mse, "epoch": epoch}
            torch.save(ckpt, out / "best.pt")
        print(f"{name} epoch {epoch} val_mse={val_mse:.6f} identity={identity:.6f}", flush=True)
    return {
        "name": name,
        "n_train": int(train["z"].shape[0]),
        "init_val_mse": init_mse,
        "identity_val_mse": identity,
        "best_val_mse": best["val_mse"],
        "best_epoch": best["epoch"],
        "beats_identity": best["val_mse"] < identity - 1e-8,
        "relative_improvement": (identity - best["val_mse"]) / max(identity, 1e-12),
        "elapsed_sec": time.time() - t0,
        "history": history,
        "promote_gate_mse_lt_0_03": best["val_mse"] < 0.03,
    }


def slice_mse(model: nn.Module, data: dict, mask: torch.Tensor) -> dict:
    if int(mask.sum()) == 0:
        return {"n": 0}
    z, e, y = data["z"][mask], data["e"][mask], data["y"][mask]
    identity = float(per_sample_mse(z, y).mean())
    pred = eval_mse(model, z, e, y)
    return {
        "n": int(mask.sum()),
        "identity_mse": identity,
        "model_mse": pred,
        "relative_improvement": (identity - pred) / max(identity, 1e-12),
    }


def _grad_l1(model: nn.Module, train: dict) -> float:
    model.train()
    pred = model(train["z"][:4], train["e"][:4])
    loss = per_sample_mse(pred, train["y"][:4]).mean()
    loss.backward()
    total = 0.0
    for param in model.parameters():
        if param.grad is not None:
            total += float(param.grad.detach().abs().sum())
    model.zero_grad(set_to_none=True)
    return total


def rerun_kernel() -> dict:
    """Replace the dead zero-product kernel run. FiLM checkpoints stay as they are."""
    torch.set_num_threads(4)
    lifts = load_lifts()
    summary_rows = json.loads((EXPORT / "summary.json").read_text())["rows"]
    train_rows = [row for row in summary_rows if row["split"] == "train"]
    val_rows = [row for row in summary_rows if row["split"] == "validation"]
    train = aligned_split("train", train_rows, lifts)
    val = aligned_split("validation", val_rows, lifts)
    reward_w = train["lift"].clamp(min=0)
    reward_w = reward_w / reward_w.mean()
    torch.manual_seed(0)
    model = TextKernelResidual()
    grad = _grad_l1(model, train)
    print(f"kernel init grad l1 {grad:.6e}", flush=True)
    if grad <= 0:
        raise RuntimeError("kernel residual still has a zero init gradient")
    run = train_one("reward_weighted_kernel", model, train, val, reward_w, 12)
    run["init_grad_l1"] = grad
    run["init_fix"] = "identity depthwise and 1x1 plus zero text deltas; first run was a product of two zero matrices and is discarded"
    high_val = val["lift"] >= float(val["lift"].median())
    best = TextKernelResidual()
    best.load_state_dict(torch.load(OUT / "reward_weighted_kernel" / "best.pt", map_location="cpu", weights_only=False)["model_state"])
    sliced = slice_mse(best, val, high_val)
    summary_path = OUT / "summary.json"
    summary = json.loads(summary_path.read_text())
    summary["runs"] = [row for row in summary["runs"] if row["name"] != "reward_weighted_kernel"]
    summary["runs"].append(run)
    summary["high_lift_val_slices"]["reward_weighted_kernel_on_high_val"] = sliced
    best_run = min(summary["runs"], key=lambda row: row["best_val_mse"])
    summary["best_run"] = best_run["name"]
    summary["best_val_mse"] = best_run["best_val_mse"]
    summary["kernel_init_fix"] = run["init_fix"]
    summary["note"] = (
        "Exploratory validation latents only. Uniform FiLM is the control. "
        "Reward weight is relu(trace loss start - best) normalized to mean 1. "
        "Kernel residual adds text-predicted deltas to an identity 3x3 depthwise kernel and an identity 1x1 mix. "
        "An earlier kernel run that multiplied two zero-initialized maps was discarded because its gradient was identically zero."
    )
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({"kernel": run["best_val_mse"], "identity": run["identity_val_mse"], "rel": run["relative_improvement"], "slice": sliced}, indent=2), flush=True)
    return summary


def main() -> dict:
    torch.set_num_threads(4)
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    lifts = load_lifts()
    summary_rows = json.loads((EXPORT / "summary.json").read_text())["rows"]
    train_rows = [row for row in summary_rows if row["split"] == "train"]
    val_rows = [row for row in summary_rows if row["split"] == "validation"]
    train = aligned_split("train", train_rows, lifts)
    val = aligned_split("validation", val_rows, lifts)
    train_lift = train["lift"]
    val_lift = val["lift"]
    positive = train_lift.clamp(min=0)
    if float(positive.sum()) <= 0:
        raise ValueError("no positive reward lift on train; refusing to invent weights")
    reward_w = positive / positive.mean()
    identity_ps = per_sample_mse(train["z"], train["y"])
    val_identity_ps = per_sample_mse(val["z"], val["y"])
    corr = float(torch.corrcoef(torch.stack([train_lift, identity_ps]))[0, 1])
    median = float(train_lift.median())
    high_train = train_lift >= median
    high_val = val_lift >= float(val_lift.median())
    lift_stats = {
        "train_mean_lift": float(train_lift.mean()),
        "train_frac_positive": float((train_lift > 0).float().mean()),
        "val_mean_lift": float(val_lift.mean()),
        "val_frac_positive": float((val_lift > 0).float().mean()),
        "train_lift_vs_latent_mse_corr": corr,
        "train_median_lift": median,
        "train_identity_mse_high_lift": float(identity_ps[high_train].mean()),
        "train_identity_mse_low_lift": float(identity_ps[~high_train].mean()),
        "val_identity_mse_high_lift": float(val_identity_ps[high_val].mean()),
        "val_identity_mse_low_lift": float(val_identity_ps[~high_val].mean()),
    }
    print(json.dumps(lift_stats, indent=2), flush=True)
    epochs = 12
    runs = []
    torch.manual_seed(0)
    runs.append(train_one("uniform_film", ConvResidualHyperNoise(), train, val, torch.ones_like(train_lift), epochs))
    torch.manual_seed(0)
    runs.append(train_one("reward_weighted_film", ConvResidualHyperNoise(), train, val, reward_w, epochs))
    torch.manual_seed(0)
    runs.append(train_one("reward_weighted_kernel", TextKernelResidual(), train, val, reward_w, epochs))
    kept = high_train.nonzero(as_tuple=False).flatten()
    high = {
        "z": train["z"][kept],
        "e": train["e"][kept],
        "y": train["y"][kept],
        "lift": train["lift"][kept],
    }
    torch.manual_seed(0)
    high_run = train_one("high_lift_film", ConvResidualHyperNoise(), high, val, torch.ones(high["z"].shape[0]), epochs)
    high_model = ConvResidualHyperNoise()
    high_model.load_state_dict(torch.load(OUT / "high_lift_film" / "best.pt", map_location="cpu", weights_only=False)["model_state"])
    weighted_model = ConvResidualHyperNoise()
    weighted_model.load_state_dict(torch.load(OUT / "reward_weighted_film" / "best.pt", map_location="cpu", weights_only=False)["model_state"])
    kernel_model = TextKernelResidual()
    kernel_model.load_state_dict(torch.load(OUT / "reward_weighted_kernel" / "best.pt", map_location="cpu", weights_only=False)["model_state"])
    slices = {
        "high_lift_film_on_high_val": slice_mse(high_model, val, high_val),
        "reward_weighted_film_on_high_val": slice_mse(weighted_model, val, high_val),
        "reward_weighted_kernel_on_high_val": slice_mse(kernel_model, val, high_val),
    }
    best_run = min(runs + [high_run], key=lambda row: row["best_val_mse"])
    summary = {
        "schema": "reward-tilt-partial-v1",
        "ts": datetime.now(timezone.utc).isoformat(),
        "export": str(EXPORT.relative_to(ROOT)),
        "held_out_vqa": False,
        "not_a_promotion": True,
        "device": "cpu",
        "epochs": epochs,
        "elapsed_sec": time.time() - t0,
        "lift_stats": lift_stats,
        "runs": runs + [high_run],
        "high_lift_val_slices": slices,
        "best_run": best_run["name"],
        "best_val_mse": best_run["best_val_mse"],
        "identity_val_mse": runs[0]["identity_val_mse"],
        "promote_gate_mse_lt_0_03": best_run["best_val_mse"] < 0.03,
        "note": "Exploratory validation latents only. Uniform FiLM is the control. Reward weight is relu(trace loss start - best) normalized to mean 1. Kernel residual generates 3x3 depthwise and 1x1 mix from the pooled text embedding.",
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({k: summary[k] for k in summary if k not in ("runs",)}, indent=2), flush=True)
    for run in summary["runs"]:
        print(f"{run['name']}: best {run['best_val_mse']:.6f} vs identity {run['identity_val_mse']:.6f} rel {run['relative_improvement']:.4%}", flush=True)
    return summary


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--kernel-only":
        rerun_kernel()
    else:
        main()
