#!/usr/bin/env python3
"""Decode identity latents for three exploratory val pairs and lay them beside teacher images.

Uses the teacher render convention: one unguided SD-Turbo step at 512, pipeline
seed 2718. Teacher panels are the shard image.png files, not a new optimization.
CPU only so this does not take the MPS device from short_tto_mps_v2.
Not a held-out BLIP-VQA score.
"""
from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
STAGING = ROOT / "data/raw/reno-staging"
RENO = STAGING / "reno"
sys.path.insert(0, str(RENO))

from models.RewardStableDiffusion import RewardStableDiffusion  # noqa: E402
from diffusers import DiffusionPipeline  # noqa: E402


SHARDS = (
    ROOT / "artifacts/kaggle_teacher_expscale0_primary_dl/teacher-expscale-shard-0-of-2/dataset",
    ROOT / "artifacts/kaggle_teacher_expscale1_primary_dl/teacher-expscale-shard-1-of-2/dataset",
)
OUT = ROOT / "artifacts/expscale_identity_teacher_gate_2026-12-01"
# First shard-0 seed of prompts already used in the teacher-only visual gate.
TARGETS = (
    ("color", "color_val:202", "9348469521338399747"),
    ("shape", "shape_val:184", "14091945886449657227"),
    ("texture", "texture_val:147", "17575936639882629149"),
)


def find_pair(prompt_id: str, seed: str) -> tuple[Path, dict]:
    # timing.json is compact (no space after ':'), so match parsed fields.
    for root in SHARDS:
        pairs = root / "pairs"
        if not pairs.is_dir():
            continue
        for folder in pairs.iterdir():
            timing_path = folder / "timing.json"
            if not timing_path.is_file():
                continue
            meta = json.loads(timing_path.read_text())
            pair = meta.get("pair") or {}
            if pair.get("prompt_id") == prompt_id and str(pair.get("seed")) == seed:
                return folder, meta
    raise FileNotFoundError(f"{prompt_id} seed {seed}")


def to_pil(image: torch.Tensor) -> Image.Image:
    arr = image.detach().float().cpu().permute(0, 2, 3, 1).numpy()
    return DiffusionPipeline.numpy_to_pil(arr)[0]


def header(width: int, text: str) -> Image.Image:
    bar = Image.new("RGB", (width, 44), "white")
    draw = ImageDraw.Draw(bar)
    draw.text((8, 6), text[:140], fill="black")
    draw.text((8, 24), text[140:280], fill="black")
    return bar


def main() -> None:
    torch.set_num_threads(2)
    OUT.mkdir(parents=True, exist_ok=True)
    located = []
    for category, prompt_id, seed in TARGETS:
        folder, meta = find_pair(prompt_id, seed)
        located.append((category, prompt_id, seed, folder, meta["pair"]["prompt"]))
        print(f"found {prompt_id} {folder.name}", flush=True)

    t0 = time.time()
    # fp16 kernels are not implemented on this CPU and the fallback does not finish
    # a UNet step in several minutes. float32 is the supported CPU path.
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

    rows = []
    panels = []
    for category, prompt_id, seed, folder, prompt in located:
        latent = np.load(folder / "initial.npy")
        z = torch.from_numpy(np.asarray(latent)).float()
        if z.ndim == 3:
            z = z.unsqueeze(0)
        z = z.to(dtype=torch.float32)
        step_t = time.time()
        with torch.inference_mode():
            image = pipe.apply(
                latents=z,
                prompt=prompt,
                num_inference_steps=1,
                guidance_scale=0.0,
                generator=torch.Generator(device="cpu").manual_seed(2718),
            )
        identity = to_pil(image)
        teacher = Image.open(folder / "image.png").convert("RGB")
        identity.save(OUT / f"{category}_identity.png")
        teacher.save(OUT / f"{category}_teacher.png")
        pair = Image.new("RGB", (identity.width + teacher.width, identity.height), "white")
        pair.paste(identity, (0, 0))
        pair.paste(teacher, (identity.width, 0))
        pair.save(OUT / f"{category}_pair.png")
        ident_arr = np.asarray(identity.resize(teacher.size), dtype=np.float32)
        teach_arr = np.asarray(teacher, dtype=np.float32)
        pixel_mse = float(np.mean((ident_arr - teach_arr) ** 2) / (255.0 ** 2))
        rows.append({
            "category": category,
            "prompt_id": prompt_id,
            "seed": seed,
            "prompt": prompt,
            "pair_dir": str(folder.relative_to(ROOT)),
            "identity_png": f"{category}_identity.png",
            "teacher_png": f"{category}_teacher.png",
            "pixel_mse_identity_vs_teacher": pixel_mse,
            "decode_sec": time.time() - step_t,
        })
        title = header(pair.width, f"{category} | {prompt_id} | {prompt} | left identity, right teacher")
        block = Image.new("RGB", (pair.width, title.height + pair.height), "white")
        block.paste(title, (0, 0))
        block.paste(pair, (0, title.height))
        panels.append(block)
        print(f"decoded {prompt_id} pixel_mse={pixel_mse:.4f} ({time.time() - step_t:.1f}s)", flush=True)

    grid = Image.new("RGB", (panels[0].width, sum(p.height for p in panels)), "white")
    y = 0
    for panel in panels:
        grid.paste(panel, (0, y))
        y += panel.height
    grid.save(OUT / "identity_vs_teacher_grid.png")
    meta = {
        "schema": "identity-teacher-visual-gate-v1",
        "ts": datetime.now(timezone.utc).isoformat(),
        "held_out_vqa": False,
        "split": "exploratory validation, not the sealed held-out VQA split",
        "decode": "SD-Turbo 1 step, guidance 0, pipeline seed 2718, cpu fp32, initial.npy",
        "teacher": "shard image.png from full ReNO",
        "elapsed_sec": time.time() - t0,
        "rows": rows,
    }
    (OUT / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta, indent=2), flush=True)


if __name__ == "__main__":
    main()
