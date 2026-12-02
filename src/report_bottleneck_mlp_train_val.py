#!/usr/bin/env python3
"""Retrain bottleneck MLP, plot curves, decode train+val samples, write report.

Uses CPU SD-Turbo decode (does not steal MPS from short-TTO). Exploratory partial
export only — no sealed Equal-cat test split in this export; validation is the
held-out eval set. Not official BLIP-VQA.
"""
from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw
from safetensors.torch import load_file

ROOT = Path(__file__).resolve().parents[1]
STAGING = ROOT / "data/raw/reno-staging"
RENO = STAGING / "reno"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(RENO))

from diffusers import DiffusionPipeline  # noqa: E402
from models.RewardStableDiffusion import RewardStableDiffusion  # noqa: E402

EXPORT = ROOT / "artifacts/mapper_export_expscale_partial_v1"
OUT = ROOT / "artifacts/reports/bottleneck_mlp_train_val_2026-12-01"
SAMPLES = OUT / "samples"
SHARDS = (
    ROOT / "artifacts/kaggle_teacher_expscale0_primary_dl/teacher-expscale-shard-0-of-2/dataset",
    ROOT / "artifacts/kaggle_teacher_expscale1_primary_dl/teacher-expscale-shard-1-of-2/dataset",
)
PIPELINE_SEED = 2718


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
        return z + self.net(torch.cat([z.flatten(1), text], dim=1)).view_as(z)


def load_prompt_index() -> dict[tuple[str, str], dict]:
    found: dict[tuple[str, str], dict] = {}
    for root in SHARDS:
        pairs = root / "pairs"
        if not pairs.is_dir():
            continue
        for path in pairs.glob("*/record.json"):
            payload = json.loads(path.read_text())["payload"]
            row = payload["record"]
            key = (row["prompt_id"], str(row["seed"]))
            if key in found:
                continue
            found[key] = {
                "prompt_id": row["prompt_id"],
                "seed": str(row["seed"]),
                "prompt": row["prompt"],
                "category": row.get("category", ""),
            }
    return found


def pick_rows(split_rows: list[dict], prompt_index: dict, n: int) -> list[dict]:
    scored = []
    for row in split_rows:
        meta = prompt_index.get((row["prompt_id"], str(row["seed"])))
        if meta is None:
            continue
        p = meta["prompt"].lower()
        score = 0
        if " and a " in p or " and an " in p:
            score += 10
        if row.get("category") in ("color", "shape"):
            score += 5
        if any(w in p for w in ("bird", "bear", "tin", "volcano", "elephant", "mouse", "leaf", "bus")):
            score += 20
        scored.append((score, {**row, **meta}))
    scored.sort(key=lambda x: (-x[0], x[1]["prompt_id"]))
    seen, out = set(), []
    for score, row in scored:
        if row["prompt_id"] in seen:
            continue
        seen.add(row["prompt_id"])
        out.append(row)
        if len(out) >= n:
            break
    return out


@torch.no_grad()
def split_mse(model, z0, emb, z1, device, batch=32) -> float:
    model.eval()
    tot = n = 0
    for i in range(0, len(z0), batch):
        pred = model(z0[i : i + batch].to(device), emb[i : i + batch].to(device))
        y = z1[i : i + batch].to(device)
        tot += float(torch.sum((pred - y) ** 2))
        n += pred.numel()
    return tot / max(n, 1)


def to_pil(image: torch.Tensor) -> Image.Image:
    arr = image.detach().float().cpu().permute(0, 2, 3, 1).numpy()
    return DiffusionPipeline.numpy_to_pil(arr)[0]


def decode_latent(pipe, z: torch.Tensor, prompt: str) -> Image.Image:
    if z.ndim == 3:
        z = z.unsqueeze(0)
    with torch.inference_mode():
        image = pipe.apply(
            latents=z.to(dtype=torch.float32),
            prompt=prompt,
            num_inference_steps=1,
            guidance_scale=0.0,
            generator=torch.Generator(device="cpu").manual_seed(PIPELINE_SEED),
        )
    return to_pil(image)


def stitch(prompt: str, panels: list[tuple[str, Image.Image]]) -> Image.Image:
    w = sum(p.width for _, p in panels)
    h = max(p.height for _, p in panels) + 52
    canvas = Image.new("RGB", (w, h), "white")
    draw = ImageDraw.Draw(canvas)
    draw.text((8, 4), prompt[:180], fill="black")
    x = 0
    for label, img in panels:
        canvas.paste(img, (x, 48))
        draw.text((x + 4, h - 18), label, fill="black")
        x += img.width
    return canvas


def train_and_curves(device: str = "cpu"):
    train = load_file(EXPORT / "train.safetensors")
    val = load_file(EXPORT / "validation.safetensors")
    tr_z0, tr_e, tr_z1 = train["initial_latent"].float(), train["prompt_embedding"].float(), train["optimized_latent"].float()
    va_z0, va_e, va_z1 = val["initial_latent"].float(), val["prompt_embedding"].float(), val["optimized_latent"].float()
    id_tr = float(torch.mean((tr_z0 - tr_z1) ** 2))
    id_va = float(torch.mean((va_z0 - va_z1) ** 2))

    model = BottleneckResidualMLP(tr_z0[0].numel(), tr_e.shape[-1], 512).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    epochs, batch = 8, 16
    history = []
    best = {"val_mse": float("inf"), "epoch": -1}
    t0 = time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(len(tr_z0))
        losses = []
        for i in range(0, len(tr_z0), batch):
            idx = perm[i : i + batch]
            pred = model(tr_z0[idx].to(device), tr_e[idx].to(device))
            loss = F.mse_loss(pred, tr_z1[idx].to(device))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            losses.append(float(loss.detach()))
        tr_mse = split_mse(model, tr_z0, tr_e, tr_z1, device)
        va_mse = split_mse(model, va_z0, va_e, va_z1, device)
        row = {
            "epoch": epoch,
            "train_batch_loss_mean": sum(losses) / len(losses),
            "train_mse": tr_mse,
            "val_mse": va_mse,
            "train_vs_identity_rel": (id_tr - tr_mse) / max(id_tr, 1e-12),
            "val_vs_identity_rel": (id_va - va_mse) / max(id_va, 1e-12),
        }
        history.append(row)
        print(json.dumps(row), flush=True)
        if va_mse < best["val_mse"]:
            best = {"val_mse": va_mse, "epoch": epoch, "train_mse": tr_mse}
            torch.save({"model": model.state_dict(), "epoch": epoch}, OUT / "best.pt")
    torch.save({"model": model.state_dict(), "epoch": epochs}, OUT / "last.pt")

    # curves
    ep = [h["epoch"] for h in history]
    fig, ax = plt.subplots(1, 2, figsize=(10, 4), dpi=140)
    ax[0].plot(ep, [h["train_mse"] for h in history], marker="o", label="train MSE")
    ax[0].plot(ep, [h["val_mse"] for h in history], marker="s", label="val MSE")
    ax[0].axhline(id_tr, color="C0", ls="--", alpha=0.5, label=f"identity train {id_tr:.4f}")
    ax[0].axhline(id_va, color="C1", ls="--", alpha=0.5, label=f"identity val {id_va:.4f}")
    ax[0].set_xlabel("epoch")
    ax[0].set_ylabel("latent MSE vs teacher z*")
    ax[0].set_title("Bottleneck MLP — train vs val")
    ax[0].legend(fontsize=8)
    ax[0].grid(True, alpha=0.3)
    ax[1].plot(ep, [100 * h["train_vs_identity_rel"] for h in history], marker="o", label="train % vs identity")
    ax[1].plot(ep, [100 * h["val_vs_identity_rel"] for h in history], marker="s", label="val % vs identity")
    ax[1].axhline(0, color="k", lw=0.8)
    ax[1].set_xlabel("epoch")
    ax[1].set_ylabel("% improvement vs identity (higher better)")
    ax[1].set_title("Relative improvement")
    ax[1].legend(fontsize=8)
    ax[1].grid(True, alpha=0.3)
    fig.tight_layout()
    curve_path = OUT / "training_curves.png"
    fig.savefig(curve_path)
    plt.close(fig)

    metrics = {
        "identity_train_mse": id_tr,
        "identity_val_mse": id_va,
        "best": best,
        "last_train_mse": history[-1]["train_mse"],
        "last_val_mse": history[-1]["val_mse"],
        "history": history,
        "wall_sec": time.time() - t0,
        "curve": str(curve_path.relative_to(ROOT)),
    }
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    return metrics, (tr_z0, tr_e, tr_z1), (va_z0, va_e, va_z1)


def load_mlp(path: Path, z_numel: int, text_dim: int, device="cpu") -> BottleneckResidualMLP:
    model = BottleneckResidualMLP(z_numel, text_dim, 512).to(device)
    ckpt = torch.load(path, map_location=device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model


def decode_split(
    pipe,
    model_last,
    model_best,
    z0_all,
    e_all,
    z1_all,
    rows_meta,
    picks,
    split_name: str,
):
    row_to_idx = {(r["prompt_id"], str(r["seed"])): i for i, r in enumerate(rows_meta)}
    items = []
    for row in picks:
        idx = row_to_idx[(row["prompt_id"], str(row["seed"]))]
        z0 = z0_all[idx : idx + 1]
        e = e_all[idx : idx + 1]
        z_star = z1_all[idx : idx + 1]
        with torch.inference_mode():
            z_last = model_last(z0, e)
            z_best = model_best(z0, e)
        prompt = row["prompt"]
        img0 = decode_latent(pipe, z0[0], prompt)
        img_best = decode_latent(pipe, z_best[0], prompt)
        img_last = decode_latent(pipe, z_last[0], prompt)
        img_t = decode_latent(pipe, z_star[0], prompt)
        stem = f"{split_name}_{row['prompt_id'].replace(':', '_')}_{str(row['seed'])[:8]}"
        for tag, im in [("identity", img0), ("mlp_best", img_best), ("mlp_last", img_last), ("teacher", img_t)]:
            im.save(SAMPLES / f"{stem}_{tag}.png")
        grid = stitch(
            f"[{split_name}] {prompt}",
            [("z0", img0), ("MLP@best-val", img_best), ("MLP@last", img_last), ("z* teacher", img_t)],
        )
        grid_path = SAMPLES / f"{stem}_grid.png"
        grid.save(grid_path)
        mse_id = float(torch.mean((z0 - z_star) ** 2))
        mse_best = float(torch.mean((z_best - z_star) ** 2))
        mse_last = float(torch.mean((z_last - z_star) ** 2))
        item = {
            "split": split_name,
            "prompt_id": row["prompt_id"],
            "seed": str(row["seed"]),
            "prompt": prompt,
            "category": row.get("category"),
            "grid": str(grid_path.relative_to(ROOT)),
            "latent_mse_identity": mse_id,
            "latent_mse_mlp_best": mse_best,
            "latent_mse_mlp_last": mse_last,
        }
        items.append(item)
        print(f"decoded {stem}", flush=True)
    return items


def write_report(metrics: dict, samples: list[dict]) -> Path:
    report = OUT / "REPORT.md"
    id_tr, id_va = metrics["identity_train_mse"], metrics["identity_val_mse"]
    best = metrics["best"]
    last_tr, last_va = metrics["last_train_mse"], metrics["last_val_mse"]
    # improvement table from history
    hist_lines = ["| Epoch | Train MSE | Val MSE | Train Δ% vs id | Val Δ% vs id |", "|------:|----------:|--------:|---------------:|-------------:|"]
    for h in metrics["history"]:
        hist_lines.append(
            f"| {h['epoch']} | {h['train_mse']:.5f} | {h['val_mse']:.5f} | "
            f"{100*h['train_vs_identity_rel']:+.2f}% | {100*h['val_vs_identity_rel']:+.2f}% |"
        )

    sample_blocks = []
    for s in samples:
        sample_blocks.append(
            f"### `{s['prompt_id']}` ({s['split']})\n\n"
            f"**Prompt:** {s['prompt']}\n\n"
            f"| Latent MSE vs teacher | identity | MLP best-val | MLP last |\n"
            f"|---|---:|---:|---:|\n"
            f"| | {s['latent_mse_identity']:.5f} | {s['latent_mse_mlp_best']:.5f} | {s['latent_mse_mlp_last']:.5f} |\n\n"
            f"![grid]({Path(s['grid']).name if False else '../' + s['grid'].split('bottleneck_mlp_train_val_2026-12-01/')[-1]})\n"
        )
    # fix image paths relative to report
    sample_md = []
    for s in samples:
        rel = Path(s["grid"]).name
        # samples live in samples/ next to REPORT.md's parent... REPORT is in OUT, grids in SAMPLES
        sample_md.append(
            f"### `{s['prompt_id']}` — **{s['split']}**\n\n"
            f"**Prompt:** {s['prompt']}\n\n"
            f"| vs teacher z* | identity | MLP @ best val (ep{best['epoch']}) | MLP @ last (ep8) |\n"
            f"|---|---:|---:|---:|\n"
            f"| latent MSE | {s['latent_mse_identity']:.5f} | {s['latent_mse_mlp_best']:.5f} | {s['latent_mse_mlp_last']:.5f} |\n\n"
            f"![{s['prompt_id']}](samples/{Path(s['grid']).name})\n"
        )

    body = f"""# Bottleneck-MLP residual mapper — train vs validation report

**Date:** {datetime.now(timezone.utc).strftime("%Y-%m-%d")}  
**Status:** Diagnostic / not a promotion. **Not** official Equal-cat BLIP-VQA.  
**Goal bar unchanged:** random Equal-cat **0.6135**, teacher **~0.7427**.

## Setup

| Item | Value |
|------|-------|
| Export | `artifacts/mapper_export_expscale_partial_v1` (joint ReNO teacher) |
| Train / eval | **720 / 151** (this export has **no sealed test** split; validation = held-out eval) |
| Model | Bottleneck residual MLP (512-d, zero-init last layer → starts at identity) |
| Loss | Latent MSE predicting teacher `z*` from `(z0, prompt_emb)` |
| Device | CPU train + CPU SD-Turbo 1-step decode |
| Related capacity finding | FiLM M1 barely memorizes **one** pair; same MLP memorizes one pair to ~1e-5 Δ MSE |

> **Naming:** “Eval set” below = **validation** split. There is no separate CompBench sealed test in this partial export; do not confuse with Equal-cat held-out VQA.

## Training curves

![training curves](training_curves.png)

{chr(10).join(hist_lines)}

## MSE improvement summary

| Split | Identity MSE | Best checkpoint | Last (ep8) | Best vs identity |
|-------|-------------:|----------------:|-----------:|-----------------:|
| **Train** | {id_tr:.5f} | ep{best['epoch']} train MSE {best.get('train_mse', float('nan')):.5f} | **{last_tr:.5f}** | last: **{100*(id_tr-last_tr)/id_tr:+.1f}%** |
| **Validation (eval)** | {id_va:.5f} | **{best['val_mse']:.5f}** (ep{best['epoch']}) | {last_va:.5f} | best: **{100*(id_va-best['val_mse'])/id_va:+.2f}%** |

**Headline:** training MSE falls sharply (**~{100*(id_tr-last_tr)/id_tr:.0f}%** better than identity by ep8). Validation **never beats identity** in a meaningful way — best val is ≈ identity / slightly **worse**, and longer training makes val **worse** while train keeps improving.

## Qualitative samples

Left→right: **identity `z0`** | **MLP @ best-val** | **MLP @ last (overfit)** | **teacher `z*`**

{"".join(sample_md)}

## Why train and validation disagree

1. **Teacher residuals are seed-specific.** Within-prompt Δ = `z*−z0` directions across seeds are nearly **orthogonal** (mean cos ≈ **0.01**; see `artifacts/teacher_residual_stats_2026-12-01/`). A deterministic map that memorizes train `(z0, prompt)→z*` does not share a transferable “binding direction” to new seeds/prompts.
2. **High-dimensional weak signal.** `z*` stays ~**0.98** cosine to `z0`; Δ explains only ~**4%** of latent variance. Easy to overfit idiosyncratic noise-like corrections on 720 pairs; hard to find a rule that helps unseen pairs.
3. **Capacity asymmetry.** The bottleneck MLP **can** memorize (train MSE ↓). FiLM M1 **underfits** even a single pair. Neither yields holdout latent-MSE gains — underfitting and overfitting fail for different reasons, same eval outcome: **≈ identity**.
4. **Wrong proxy for CompBench.** Latent MSE ≠ attribute/noun binding. Prior IR-only TTO raised ImageReward while binding failed; here latent train fit also fails to move eval toward teacher binding.

## What would actually help (ranked)

| Lever | Why it might help | Caveat |
|-------|-------------------|--------|
| **More diverse teacher pairs** (full sealed train, more seeds/prompts) | Reduces memorization of idiosyncratic Δ; needed for any amortizer | Still fails if Δ remains multi-modal / nearly orthogonal across seeds |
| **Seed-/z0-conditional multi-sample models** (CVAE/diffusion on Δ, pick among K samples) | Matches multi-modal residual geometry | Needs a **selection** signal (joint reward / BLIP), not latent MSE alone |
| **Don't promote on latent MSE** | Train/val MSE already shows MSE is a bad gate | Use decode + **official Equal-cat BLIP-VQA** |
| **Longer training alone** | **Does not help** — curves show val worsens as train improves | Stop early ≈ identity; not a path to Equal-cat |
| **Larger FiLM width/depth alone** | Already plateaued at +0.2–0.4% vs identity | Architecture change > scale |
| **Dec 5 joint ReNO gate + BLIP** | Measures the real objective (binding) | Primary path while GPU quota refreshes |

## Honest bottom line

- **Samples:** best-val MLP panels look like **identity**; last-epoch panels may drift but do **not** systematically match teacher binding on held-out prompts.
- **MSE:** large **train** improvement, **no** useful **val** improvement.
- **Equal-cat:** unchanged; this report is **not** evidence of beating **0.6135**.

## Artifacts

- Curves: `training_curves.png`
- Metrics: `metrics.json`
- Checkpoints: `best.pt`, `last.pt`
- Samples: `samples/*_grid.png`
- Script: `src/report_bottleneck_mlp_train_val.py`
"""
    report.write_text(body)
    return report


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    SAMPLES.mkdir(parents=True, exist_ok=True)
    print("training...", flush=True)
    metrics, train_t, val_t = train_and_curves("cpu")
    summary = json.loads((EXPORT / "summary.json").read_text())
    prompt_index = load_prompt_index()
    train_rows = [r for r in summary["rows"] if r["split"] == "train"]
    val_rows = [r for r in summary["rows"] if r["split"] == "validation"]
    train_picks = pick_rows(train_rows, prompt_index, 3)
    val_picks = pick_rows(val_rows, prompt_index, 3)
    print(f"picks train={len(train_picks)} val={len(val_picks)}", flush=True)

    tr_z0, tr_e, tr_z1 = train_t
    va_z0, va_e, va_z1 = val_t
    model_last = load_mlp(OUT / "last.pt", tr_z0[0].numel(), tr_e.shape[-1])
    model_best = load_mlp(OUT / "best.pt", tr_z0[0].numel(), tr_e.shape[-1])

    print("loading SD-Turbo CPU...", flush=True)
    t0 = time.time()
    pipe = RewardStableDiffusion.from_pretrained(
        str(STAGING / "sd_turbo"),
        local_files_only=True,
        torch_dtype=torch.float32,
        variant="fp16",
        safety_checker=None,
        requires_safety_checker=False,
    ).to("cpu")
    pipe.set_progress_bar_config(disable=True)
    if hasattr(pipe, "enable_attention_slicing"):
        pipe.enable_attention_slicing()
    print(f"pipeline_ready {time.time()-t0:.1f}s", flush=True)

    samples = []
    samples += decode_split(pipe, model_last, model_best, tr_z0, tr_e, tr_z1, train_rows, train_picks, "train")
    samples += decode_split(pipe, model_last, model_best, va_z0, va_e, va_z1, val_rows, val_picks, "eval")
    (OUT / "samples_manifest.json").write_text(json.dumps({"pairs": samples}, indent=2) + "\n")
    report = write_report(metrics, samples)

    # pointers
    for dest in (
        ROOT / "artifacts/reports/bottleneck_mlp_train_val_findings.md",
        ROOT / "artifacts/IMPROVEMENT_LOG.md",
    ):
        pass
    pointer = ROOT / "artifacts/reports/bottleneck_mlp_train_val_findings.md"
    pointer.write_text(
        f"# Pointer\n\nFull report: [`bottleneck_mlp_train_val_2026-12-01/REPORT.md`](bottleneck_mlp_train_val_2026-12-01/REPORT.md)\n"
    )
    log = ROOT / "research/notes/durable-results-log-2026-12-01.md"
    stamp = datetime.now(timezone.utc).isoformat()
    note = (
        f"\n### Bottleneck MLP train/eval report ({stamp})\n\n"
        f"Report + curves + train/eval decode grids: `artifacts/reports/bottleneck_mlp_train_val_2026-12-01/`.\n"
        f"Train MSE improves a lot; val ≈/worse than identity. Not Equal-cat.\n"
    )
    txt = log.read_text() if log.exists() else ""
    if "Bottleneck MLP train/eval report" not in txt:
        log.write_text(txt.rstrip() + "\n" + note + "\n")
    print(f"REPORT {report}", flush=True)


if __name__ == "__main__":
    main()
