#!/usr/bin/env python3
"""Regenerate held-out M3 PNGs from fixed checkpoint + existing initial.npy.

Does not rewrite random/teacher/M1/M2. Uses frozen prompt embeddings from
generation.json and initial latents from heldout-images.zip. Requires a local
SD-Turbo FP16 checkout (CUDA or MPS). Writes a sibling artifact directory.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mapper_training import load_mapper  # noqa: E402

ZIP = ROOT / "artifacts/heldout_complete_v9/heldout-images.zip"
GENERATION = ROOT / "artifacts/heldout_complete_v9/generation.json"
DEFAULT_CKPT = ROOT / "artifacts/m3_retrain_fixed_20261203T122949Z/best.pt"


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _pick_device(prefer: str | None) -> torch.device:
    if prefer:
        return torch.device(prefer)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    raise RuntimeError("CUDA or MPS required for SD-Turbo decode")


def _load_pipe(sd_root: Path, device: torch.device):
    # Must match held-out generation: ReNO RewardStableDiffusion.apply + Euler trailing.
    # AutoPipeline __call__ can decode near-init latents as collapsed/non-semantic images.
    reno = ROOT / "data/raw/reno-staging/reno"
    sys.path.insert(0, str(reno))
    from models.RewardStableDiffusion import RewardStableDiffusion  # type: ignore
    from diffusers import EulerDiscreteScheduler

    pipe = RewardStableDiffusion.from_pretrained(
        str(sd_root),
        torch_dtype=torch.float16,
        variant="fp16",
        use_safetensors=True,
        local_files_only=True,
        memsave=False,
    ).to(device)
    pipe.scheduler = EulerDiscreteScheduler.from_config(
        pipe.scheduler.config, timestep_spacing="trailing"
    )
    if not isinstance(pipe.scheduler, EulerDiscreteScheduler) or pipe.scheduler.config.timestep_spacing != "trailing":
        raise ValueError("unexpected scheduler for held-out M3 regen")
    return pipe, "reward_stable_diffusion_apply"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, default=DEFAULT_CKPT)
    ap.add_argument("--sd-turbo", type=Path, required=True)
    ap.add_argument("--device", default=None)
    ap.add_argument("--steps", type=int, nargs="+", default=[1, 2, 4, 8])
    ap.add_argument("--mapper-seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0, help="smoke: first N unique pairs")
    ap.add_argument("--primary-steps", type=int, default=4, help="PNG method name m3 uses this step count")
    args = ap.parse_args()

    device = _pick_device(args.device)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = ROOT / f"artifacts/heldout_m3_regen_{stamp}"
    out.mkdir(parents=True, exist_ok=False)
    images = out / "heldout-images"
    images.mkdir()
    print(json.dumps({"out": str(out), "device": str(device)}), flush=True)

    gen = json.loads(GENERATION.read_text())
    # one record per pair (use teacher rows as carriers of prompt/seed/category)
    by_pair = {}
    for r in gen["records"]:
        if r["method"] != "teacher":
            continue
        pair = Path(r["image_path"]).parent.name
        by_pair[pair] = r
    pairs = sorted(by_pair)
    if args.limit > 0:
        pairs = pairs[: args.limit]
    print(json.dumps({"n_pairs": len(pairs)}), flush=True)

    model = load_mapper(args.checkpoint, device=str(device))
    pipe, pipe_kind = _load_pipe(args.sd_turbo.resolve(), device)
    print(json.dumps({"pipe": pipe_kind, "ckpt_sha256": _sha(args.checkpoint)}), flush=True)

    records = []
    failures = []
    with zipfile.ZipFile(ZIP) as zf:
        for i, pair in enumerate(pairs, 1):
            row = by_pair[pair]
            folder = images / pair
            folder.mkdir(parents=True, exist_ok=True)
            initial = np.load(zf.open(f"{pair}/initial.npy"))
            # prompt embedding: prefer teacher sidecar if present else recompute later
            z = torch.from_numpy(initial).to(device=device, dtype=torch.float32)
            if z.ndim == 3:
                z = z.unsqueeze(0)
            # Must match teacher training policy: CLIP pooler_output, not token mean.
            from real_teacher_dataset import prompt_embedding

            with torch.no_grad():
                text = prompt_embedding(pipe, row["prompt"]).to(device=device, dtype=torch.float32)
            if text.shape[0] != z.shape[0]:
                text = text.expand(z.shape[0], -1)

            for steps in args.steps:
                g = torch.Generator(device="cpu").manual_seed(args.mapper_seed + steps)
                try:
                    mapped = model.map(z, text, generator=g, sample_steps=steps)
                except Exception as exc:
                    failures.append({"pair": pair, "steps": steps, "reason": f"map:{exc}"})
                    continue
                if not torch.isfinite(mapped).all():
                    failures.append({"pair": pair, "steps": steps, "reason": "nonfinite_mapped"})
                    continue
                latent = mapped.to(device=device, dtype=torch.float16)
                # Match heldout_images.py: CUDA generator on CUDA; MPS uses CPU generator.
                gen_device = device if device.type == "cuda" else torch.device("cpu")
                gen_g = torch.Generator(device=gen_device).manual_seed(2718)
                try:
                    with torch.no_grad():
                        image = pipe.apply(
                            latents=latent,
                            prompt=row["prompt"],
                            generator=gen_g,
                            num_inference_steps=1,
                            guidance_scale=0.0,
                            height=512,
                            width=512,
                        )
                except Exception as exc:
                    failures.append({"pair": pair, "steps": steps, "reason": f"decode:{exc}"})
                    continue
                if image.ndim == 4:
                    image = image[0]
                arr = (image.detach().float().cpu().clamp(0, 1).permute(1, 2, 0).numpy() * 255).round().astype("uint8")
                method = f"m3_{steps}"
                png = folder / f"{method}.png"
                Image.fromarray(arr).save(png)
                np.save(folder / f"{method}-output.npy", mapped.detach().float().cpu().numpy())
                if steps == args.primary_steps:
                    # canonical Equal-cat name
                    Image.fromarray(arr).save(folder / "m3.png")
                    np.save(folder / "m3-output.npy", mapped.detach().float().cpu().numpy())
                rec = {
                    "prompt_id": row["prompt_id"],
                    "seed": row["seed"],
                    "prompt": row["prompt"],
                    "category": row["category"],
                    "group_id": row["group_id"],
                    "method": "m3" if steps == args.primary_steps else method,
                    "sample_steps": steps,
                    "image_path": str(png.relative_to(out)),
                    "image_sha256": _sha(png),
                }
                records.append(rec)
            print(json.dumps({"done_pair": i, "pair": pair, "n_failures": len(failures)}), flush=True)

    summary = {
        "schema": "heldout-m3-regen-v1",
        "ts": datetime.now(timezone.utc).isoformat(),
        "device": str(device),
        "checkpoint": str(args.checkpoint),
        "checkpoint_sha256": _sha(args.checkpoint),
        "sd_turbo": str(args.sd_turbo),
        "pipe": pipe_kind,
        "n_pairs": len(pairs),
        "n_records": len(records),
        "n_failures": len(failures),
        "primary_steps": args.primary_steps,
        "steps": args.steps,
        "records": records,
        "failures": failures,
    }
    (out / "generation_m3.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({k: summary[k] for k in summary if k not in ("records", "failures")}, indent=2), flush=True)
    if not any(r["method"] == "m3" for r in records):
        raise SystemExit("no primary m3 images written")


if __name__ == "__main__":
    main()
