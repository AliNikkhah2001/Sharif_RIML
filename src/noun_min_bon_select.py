#!/usr/bin/env python3
"""Noun-min CLIP Best-of-N selection for SD-Turbo (inference-time binding aid).

Given a prompt and noun phrases, draw N latents, decode once each, score with
CLIP, and pick argmax of min_i CLIP(image, noun_i). Also reports ImageReward
and full-prompt CLIP for comparison.

Used by the enhancement campaign and Dec5 gate toolkit. Not Equal-cat BLIP.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import clip
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
STAGING = ROOT / "data/raw/reno-staging"
RENO = STAGING / "reno"
sys.path.insert(0, str(RENO))
sys.path.insert(0, str(ROOT / "src"))

from models.RewardStableDiffusion import RewardStableDiffusion  # noqa: E402
from short_tto_mps_experiment import LocalImageRewardLoss, clip_img_transform  # noqa: E402

# Official gate noun slots (from short_reno_gate_entry.ATTRIBUTE_SLOTS)
GATE_NOUN_PROMPTS = (
    {
        "prompt_id": "color_val:136",
        "text": "a brown bird and a blue bear",
        "nouns": ("brown bird", "blue bear"),
        "required": ("bird",),
    },
    {
        "prompt_id": "shape_val:83",
        "text": "a round cookie and a square tin",
        "nouns": ("round cookie", "square tin"),
        "required": ("square tin",),
    },
    {
        "prompt_id": "shape_val:181",
        "text": "a pyramidal mountain and a conical volcano",
        "nouns": ("pyramidal mountain", "conical volcano"),
        "required": ("conical volcano",),
    },
)


@torch.no_grad()
def clip_sims(model, preprocess, pil: Image.Image, texts: list[str], device) -> list[float]:
    image = preprocess(pil).unsqueeze(0).to(device)
    tokens = clip.tokenize(list(texts), truncate=True).to(device)
    image_f = F.normalize(model.encode_image(image).float(), dim=-1)
    text_f = F.normalize(model.encode_text(tokens).float(), dim=-1)
    return [float(x) for x in (image_f @ text_f.T).squeeze(0).cpu()]


def stitch(title: str, panels: list[tuple[str, Image.Image]]) -> Image.Image:
    w = sum(p.width for _, p in panels)
    h = max(p.height for _, p in panels) + 52
    canvas = Image.new("RGB", (w, h), "white")
    draw = ImageDraw.Draw(canvas)
    draw.text((8, 4), title[:200], fill="black")
    x = 0
    for label, img in panels:
        canvas.paste(img, (x, 48))
        draw.text((x + 4, h - 18), label[:40], fill="black")
        x += img.width
    return canvas


def _relpath(path: Path) -> str:
    path = path.resolve()
    root = ROOT.resolve()
    try:
        return str(path.relative_to(root))
    except ValueError:
        return str(path)


def run_bon(
    *,
    prompts: list[dict],
    n: int,
    out: Path,
    seed: int,
    device: torch.device,
    with_ir: bool = True,
) -> dict:
    out = out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    samples = out / "samples"
    samples.mkdir(exist_ok=True)
    dtype = torch.float32
    # Keep CLIP on CPU to reduce MPS jetsam kills when SD-Turbo already occupies GPU memory.
    clip_device = torch.device("cpu")
    pipe = RewardStableDiffusion.from_pretrained(
        str(STAGING / "sd_turbo"),
        local_files_only=True,
        torch_dtype=dtype,
        variant="fp16",
        safety_checker=None,
        requires_safety_checker=False,
    ).to(device)
    pipe.set_progress_bar_config(disable=True)
    clip_model, clip_pre = clip.load("ViT-B/32", device=clip_device, jit=False)
    clip_model.eval()
    reward = None
    preprocess = None
    if with_ir:
        reward = LocalImageRewardLoss(
            device=device,
            dtype=dtype,
            ckpt=STAGING / "image_reward" / "ImageReward.pt",
            med_config=STAGING / "image_reward" / "med_config.json",
        )
        preprocess = clip_img_transform(224)
    print("models_ready", flush=True)

    from diffusers import DiffusionPipeline

    results = []
    t0 = time.time()
    for pinfo in prompts:
        prompt = pinfo["text"]
        nouns = list(pinfo["nouns"])
        pid = pinfo["prompt_id"].replace(":", "_")
        print(f"=== {pinfo['prompt_id']} nouns={nouns} ===", flush=True)
        cands = []
        id_salt = sum(ord(c) for c in pinfo["prompt_id"]) * 97
        for k in range(n):
            path = (samples / f"{pid}_k{k:02d}.png").resolve()
            if path.exists():
                pil = Image.open(path).convert("RGB")
                img_t = None
            else:
                g = torch.Generator(device=device).manual_seed(seed + id_salt + k)
                z = torch.randn(1, 4, 64, 64, device=device, dtype=dtype, generator=g)
                g2 = torch.Generator(device=device).manual_seed(seed + id_salt + k)
                with torch.inference_mode():
                    img_t = pipe.apply(
                        latents=z,
                        prompt=prompt,
                        num_inference_steps=1,
                        guidance_scale=0.0,
                        generator=g2,
                    )
                pil = DiffusionPipeline.numpy_to_pil(
                    img_t.detach().float().cpu().permute(0, 2, 3, 1).numpy()
                )[0]
                pil.save(path)
                del z, g, g2
            noun_sims = clip_sims(clip_model, clip_pre, pil, nouns, clip_device)
            noun_min = min(noun_sims)
            noun_product = 1.0
            for s in noun_sims:
                noun_product *= max(float(s), 1e-8)
            full_clip = clip_sims(clip_model, clip_pre, pil, [prompt], clip_device)[0]
            ir = None
            if reward is not None and img_t is not None:
                loss = float(reward(preprocess(img_t), prompt).detach().cpu())
                ir = 2.0 - loss
            if img_t is not None:
                del img_t
            cands.append(
                {
                    "k": k,
                    "ir": ir,
                    "clip_full": full_clip,
                    "noun_sims": noun_sims,
                    "noun_min": noun_min,
                    "noun_product": noun_product,
                    "path": _relpath(path),
                    "png": str(path),
                }
            )
            print(
                f"  k{k}: ir={ir} clip={full_clip:.3f} noun_min={noun_min:.3f} "
                f"noun_prod={noun_product:.4f} {noun_sims}",
                flush=True,
            )
            del pil
            if device.type == "mps" and (k + 1) % 2 == 0:
                torch.mps.empty_cache()

        identity = cands[0]
        pick_noun = max(cands, key=lambda c: c["noun_min"])
        pick_prod = max(cands, key=lambda c: c["noun_product"])
        pick_clip = max(cands, key=lambda c: c["clip_full"])
        has_ir = any(c["ir"] is not None for c in cands)
        pick_ir = max(cands, key=lambda c: c["ir"]) if has_ir else identity

        def _load(c: dict) -> Image.Image:
            return Image.open(c["png"]).convert("RGB")

        panels = [
            (f"id k0 nmin={identity['noun_min']:.2f}", _load(identity)),
            (f"BoN-nounMin k{pick_noun['k']} {pick_noun['noun_min']:.2f}", _load(pick_noun)),
            (f"BoN-nounProd k{pick_prod['k']} {pick_prod['noun_product']:.3f}", _load(pick_prod)),
            (f"BoN-CLIP k{pick_clip['k']} {pick_clip['clip_full']:.2f}", _load(pick_clip)),
        ]
        if has_ir:
            panels.insert(1, (f"BoN-IR k{pick_ir['k']} IR={pick_ir['ir']:.2f}", _load(pick_ir)))
        grid = stitch(f"{pinfo['prompt_id']}: {prompt}", panels)
        grid_path = (samples / f"{pid}_grid.png").resolve()
        grid.save(grid_path)
        # also save selected alone for gate tooling
        nounmin_best = (samples / f"{pid}_nounmin_best.png").resolve()
        _load(pick_noun).save(nounmin_best)
        nounprod_best = (samples / f"{pid}_nounprod_best.png").resolve()
        _load(pick_prod).save(nounprod_best)
        del panels, grid
        if device.type == "mps":
            torch.mps.empty_cache()
        score_keys = ("k", "ir", "clip_full", "noun_min", "noun_product", "noun_sims")
        row = {
            "prompt_id": pinfo["prompt_id"],
            "text": prompt,
            "nouns": nouns,
            "required": list(pinfo.get("required", [])),
            "n": n,
            "identity": {k: identity[k] for k in score_keys},
            "pick_ir": {k: pick_ir[k] for k in score_keys},
            "pick_noun_min": {k: pick_noun[k] for k in score_keys},
            "pick_noun_product": {k: pick_prod[k] for k in score_keys},
            "pick_clip": {k: pick_clip[k] for k in score_keys},
            "delta_noun_min": pick_noun["noun_min"] - identity["noun_min"],
            "delta_noun_product": pick_prod["noun_product"] - identity["noun_product"],
            "delta_ir": (pick_ir["ir"] - identity["ir"]) if pick_ir["ir"] is not None else None,
            "grid": _relpath(grid_path),
            "nounmin_best_png": _relpath(nounmin_best),
            "nounprod_best_png": _relpath(nounprod_best),
        }
        results.append(row)

    summary = {
        "schema": "noun-min-bon-select-v2",
        "ts": datetime.now(timezone.utc).isoformat(),
        "n": n,
        "seed": seed,
        "device": str(device),
        "not_equal_cat_blip": True,
        "mean_delta_noun_min": sum(r["delta_noun_min"] for r in results) / max(len(results), 1),
        "frac_noun_min_improves": sum(1 for r in results if r["delta_noun_min"] > 0) / max(len(results), 1),
        "mean_delta_noun_product": sum(r["delta_noun_product"] for r in results) / max(len(results), 1),
        "frac_noun_product_improves": sum(1 for r in results if r["delta_noun_product"] > 0)
        / max(len(results), 1),
        "results": results,
        "wall_sec": time.time() - t0,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--seed", type=int, default=20261202)
    ap.add_argument("--out", type=Path, default=ROOT / "artifacts/reports/noun_min_bon_gate_nouns_2026-12-02")
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--no-ir", action="store_true", help="Skip ImageReward (much faster; noun-min/CLIP only)")
    ap.add_argument("--prompts-json", type=Path, default=None, help="Optional list of {prompt_id,text,nouns,required}")
    ap.add_argument("--skip-ids", type=str, default="", help="Comma-separated prompt_ids to skip")
    args = ap.parse_args()
    device = torch.device("cpu" if args.cpu or not torch.backends.mps.is_available() else "mps")
    if args.prompts_json is not None:
        prompts = json.loads(args.prompts_json.read_text())
    else:
        prompts = list(GATE_NOUN_PROMPTS)
    skip = {x.strip() for x in args.skip_ids.split(",") if x.strip()}
    if skip:
        prompts = [p for p in prompts if p["prompt_id"] not in skip]
    summary = run_bon(
        prompts=prompts,
        n=args.n,
        out=args.out,
        seed=args.seed,
        device=device,
        with_ir=not args.no_ir,
    )
    print(json.dumps({k: v for k, v in summary.items() if k != "results"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
