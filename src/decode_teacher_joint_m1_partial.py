#!/usr/bin/env python3
"""Decode validation pairs: identity z0, M1-mapped z_hat, teacher z* (joint export).

Uses CPU float32 SD-Turbo so this does not compete with resumed short-TTO on MPS.
Not official Equal-cat BLIP-VQA; exploratory partial export validation only.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw
from safetensors.torch import load_file

ROOT = Path(__file__).resolve().parents[1]
STAGING = ROOT / "data/raw/reno-staging"
RENO = STAGING / "reno"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(RENO))

from diffusers import DiffusionPipeline  # noqa: E402
from models.RewardStableDiffusion import RewardStableDiffusion  # noqa: E402
from mapper_training import load_mapper  # noqa: E402

EXPORT = ROOT / "artifacts/mapper_export_expscale_partial_v1"
SHARDS = (
    ROOT / "artifacts/kaggle_teacher_expscale0_primary_dl/teacher-expscale-shard-0-of-2/dataset",
    ROOT / "artifacts/kaggle_teacher_expscale1_primary_dl/teacher-expscale-shard-1-of-2/dataset",
)
DEFAULT_CKPT = ROOT / "artifacts/teacher_joint_m1_partial_2026-12-01/m1_w16_last.pt"
DEFAULT_OUT = ROOT / "artifacts/teacher_joint_m1_partial_2026-12-01/decode"
PIPELINE_SEED = 2718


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
                "pair_dir": path.parent,
            }
    return found


def pick_val_rows(summary_rows: list[dict], prompt_index: dict, n: int) -> list[dict]:
    """Prefer two-object color/shape validation prompts (binding-relevant wording)."""
    val = [row for row in summary_rows if row["split"] == "validation"]
    scored: list[tuple[int, dict]] = []
    for row in val:
        meta = prompt_index.get((row["prompt_id"], str(row["seed"])))
        if meta is None:
            continue
        prompt = meta["prompt"].lower()
        score = 0
        if " and a " in prompt or " and an " in prompt:
            score += 10
        if row["category"] in ("color", "shape"):
            score += 5
        if any(w in prompt for w in ("bird", "bear", "tin", "volcano", "elephant", "mouse", "stoplight", "traffic")):
            score += 20
        if score > 0:
            scored.append((score, {**row, **meta}))
    scored.sort(key=lambda item: (-item[0], item[1]["prompt_id"], item[1]["seed"]))
    seen_prompt: set[str] = set()
    disjoint: list[tuple[int, dict]] = []
    for score, row in scored:
        if row["prompt_id"] in seen_prompt:
            continue
        seen_prompt.add(row["prompt_id"])
        disjoint.append((score, row))
    scored = disjoint
    if len(scored) < n:
        for row in val:
            meta = prompt_index.get((row["prompt_id"], str(row["seed"])))
            if meta is None:
                continue
            bundle = {**row, **meta}
            if bundle not in [s[1] for s in scored]:
                scored.append((0, bundle))
            if len(scored) >= n:
                break
    return [item[1] for item in scored[:n]]


def to_pil(image: torch.Tensor) -> Image.Image:
    arr = image.detach().float().cpu().permute(0, 2, 3, 1).numpy()
    return DiffusionPipeline.numpy_to_pil(arr)[0]


def decode_latent(pipe, z: torch.Tensor, prompt: str) -> Image.Image:
    if z.ndim == 3:
        z = z.unsqueeze(0)
    z = z.to(dtype=torch.float32)
    with torch.inference_mode():
        image = pipe.apply(
            latents=z,
            prompt=prompt,
            num_inference_steps=1,
            guidance_scale=0.0,
            generator=torch.Generator(device="cpu").manual_seed(PIPELINE_SEED),
        )
    return to_pil(image)


def stitch_row(prompt: str, panels: list[tuple[str, Image.Image]]) -> Image.Image:
    w = sum(p.width for _, p in panels)
    h = max(p.height for _, p in panels) + 48
    canvas = Image.new("RGB", (w, h), "white")
    draw = ImageDraw.Draw(canvas)
    draw.text((8, 4), prompt[:200], fill="black")
    x = 0
    for label, img in panels:
        canvas.paste(img, (x, 48))
        draw.text((x + 4, h - 16), label, fill="black")
        x += img.width
    return canvas


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CKPT)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--n-pairs", type=int, default=4)
    args = parser.parse_args()

    summary = json.loads((EXPORT / "summary.json").read_text())
    prompt_index = load_prompt_index()
    picks = pick_val_rows(summary["rows"], prompt_index, args.n_pairs)
    if not picks:
        raise SystemExit("no validation rows with shard metadata")

    val = load_file(EXPORT / "validation.safetensors")
    z_all = val["initial_latent"].float()
    e_all = val["prompt_embedding"].float()
    y_all = val["optimized_latent"].float()
    val_rows = [r for r in summary["rows"] if r["split"] == "validation"]
    if len(val_rows) != z_all.shape[0]:
        raise ValueError(f"validation rows {len(val_rows)} != tensors {z_all.shape[0]}")
    row_to_idx = {(r["prompt_id"], str(r["seed"])): i for i, r in enumerate(val_rows)}

    model = load_mapper(args.checkpoint, device="cpu")
    args.out.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    pipe = RewardStableDiffusion.from_pretrained(
        str(STAGING / "sd_turbo"),
        local_files_only=True,
        torch_dtype=torch.float32,
        variant="fp16",
        safety_checker=None,
        requires_safety_checker=False,
    )
    pipe = pipe.to("cpu")
    pipe.set_progress_bar_config(disable=True)
    if hasattr(pipe, "enable_attention_slicing"):
        pipe.enable_attention_slicing()
    print(f"pipeline_ready {time.time() - t0:.1f}s", flush=True)

    manifest = []
    for row in picks:
        idx = row_to_idx[(row["prompt_id"], str(row["seed"]))]
        z0 = z_all[idx : idx + 1]
        e = e_all[idx : idx + 1]
        z_star = y_all[idx : idx + 1]
        with torch.inference_mode():
            z_map = model.map(z0, e)
        prompt = row["prompt"]
        identity = decode_latent(pipe, z0[0], prompt)
        mapped = decode_latent(pipe, z_map[0], prompt)
        teacher = decode_latent(pipe, z_star[0], prompt)
        stem = f"{row['prompt_id'].replace(':', '_')}_{str(row['seed'])[:8]}"
        identity.save(args.out / f"{stem}_identity.png")
        mapped.save(args.out / f"{stem}_m1.png")
        teacher.save(args.out / f"{stem}_teacher.png")
        grid = stitch_row(
            prompt,
            [
                ("z0", identity),
                ("M1-w16", mapped),
                ("z*", teacher),
            ],
        )
        grid_path = args.out / f"{stem}_grid.png"
        grid.save(grid_path)
        latent_mse_id = float(torch.mean((z0 - z_star) ** 2))
        latent_mse_map = float(torch.mean((z_map - z_star) ** 2))
        manifest.append(
            {
                "prompt_id": row["prompt_id"],
                "seed": str(row["seed"]),
                "prompt": prompt,
                "category": row.get("category"),
                "grid": str(grid_path.relative_to(ROOT)),
                "latent_mse_identity_vs_teacher": latent_mse_id,
                "latent_mse_m1_vs_teacher": latent_mse_map,
                "m1_beats_identity_latent": latent_mse_map < latent_mse_id,
            }
        )
        print(f"wrote {grid_path.name}", flush=True)

    out_summary = {
        "schema": "teacher-joint-m1-decode-v1",
        "ts": datetime.now(timezone.utc).isoformat(),
        "checkpoint": str(args.checkpoint.relative_to(ROOT)),
        "not_equal_cat_blip": True,
        "pairs": manifest,
    }
    (args.out / "decode_summary.json").write_text(json.dumps(out_summary, indent=2) + "\n")
    print(json.dumps(out_summary, indent=2), flush=True)


if __name__ == "__main__":
    main()