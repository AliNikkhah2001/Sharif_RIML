#!/usr/bin/env python3
"""Best-of-N enhancement campaign: IR vs global CLIP vs noun-min CLIP selection.

Hypothesis: selecting among N SD-Turbo samples with a *disentangled* noun CLIP
score (min over noun phrases) improves binding vs identity / IR-only pick.

Not official Equal-cat BLIP-VQA. Writes grids + metrics under
artifacts/reports/enhancement_campaign_2026-12-02/.
"""
from __future__ import annotations

import json
import re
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
import ImageReward as RM  # noqa: E402
from short_tto_mps_experiment import LocalImageRewardLoss, clip_img_transform  # noqa: E402

OUT = ROOT / "artifacts/reports/enhancement_campaign_2026-12-02"
SAMPLES = OUT / "samples"

# Binding-focused validation-style prompts (CompBench-like).
PROMPTS = [
    {"id": "bird_bear", "text": "a brown bird and a blue bear"},
    {"id": "leaf_butterfly", "text": "a yellow leaf and a green butterfly"},
    {"id": "elephant_mouse", "text": "The big elephant and the small mouse made an unlikely pair."},
    {"id": "square_tin", "text": "a square tin and a round cookie"},
]


def noun_phrases(text: str) -> list[str]:
    t = text.strip()
    # Prefer "X and Y" splits for CompBench-style prompts.
    m = re.split(r"\band(?:\s+a|\s+an|\s+the)?\b", t, maxsplit=1, flags=re.I)
    if len(m) == 2:
        left = re.sub(r"^(a|an|the)\s+", "", m[0].strip(), flags=re.I)
        right = re.sub(r"^(a|an|the)\s+", "", m[1].strip(), flags=re.I)
        # trim trailing clause on elephant/mouse style
        right = re.split(r"[.]", right)[0].strip()
        phrases = [p for p in (left, right) if len(p) > 2]
        if len(phrases) >= 2:
            return phrases[:3]
    # stoplights fallback
    if "stoplight" in t.lower():
        return ["yellow stoplights", "snow covered street"]
    words = [w for w in re.findall(r"[A-Za-z]+", t) if len(w) > 3]
    return words[:2] if words else [t]


@torch.no_grad()
def decode(pipe, z, prompt: str, device, generator) -> Image.Image:
    image = pipe.apply(
        latents=z,
        prompt=prompt,
        num_inference_steps=1,
        guidance_scale=0.0,
        generator=generator,
    )
    arr = image.detach().float().cpu().permute(0, 2, 3, 1).numpy()
    from diffusers import DiffusionPipeline

    return DiffusionPipeline.numpy_to_pil(arr)[0]


@torch.no_grad()
def ir_score(reward: LocalImageRewardLoss, image_tensor: torch.Tensor, prompt: str, preprocess) -> float:
    # LocalImageRewardLoss returns a loss (lower better). Report as reward ≈ 2 - loss.
    loss = float(reward(preprocess(image_tensor), prompt).detach().cpu())
    return 2.0 - loss


@torch.no_grad()
def clip_scores(clip_model, clip_preprocess, pil: Image.Image, texts: list[str], device) -> list[float]:
    image = clip_preprocess(pil).unsqueeze(0).to(device)
    tokens = clip.tokenize(texts, truncate=True).to(device)
    image_f = clip_model.encode_image(image)
    text_f = clip_model.encode_text(tokens)
    image_f = F.normalize(image_f.float(), dim=-1)
    text_f = F.normalize(text_f.float(), dim=-1)
    sims = (image_f @ text_f.T).squeeze(0)
    return [float(x) for x in sims.cpu()]


def stitch(title: str, panels: list[tuple[str, Image.Image]]) -> Image.Image:
    w = sum(p.width for _, p in panels)
    h = max(p.height for _, p in panels) + 56
    canvas = Image.new("RGB", (w, h), "white")
    draw = ImageDraw.Draw(canvas)
    draw.text((8, 4), title[:200], fill="black")
    x = 0
    for label, img in panels:
        canvas.paste(img, (x, 48))
        draw.text((x + 4, h - 18), label, fill="black")
        x += img.width
    return canvas


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    SAMPLES.mkdir(parents=True, exist_ok=True)
    n_candidates = int(__import__("os").environ.get("BON_N", "6"))
    master_seed = 20261202
    # Resume-friendly: skip prompts that already have grids unless FORCE=1
    force = __import__("os").environ.get("BON_FORCE", "0") == "1"
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    dtype = torch.float32

    print(f"device={device} n={n_candidates}", flush=True)
    pipe = RewardStableDiffusion.from_pretrained(
        str(STAGING / "sd_turbo"),
        local_files_only=True,
        torch_dtype=dtype,
        variant="fp16",
        safety_checker=None,
        requires_safety_checker=False,
    ).to(device)
    pipe.set_progress_bar_config(disable=True)
    reward = LocalImageRewardLoss(
        device=device,
        dtype=dtype,
        ckpt=STAGING / "image_reward" / "ImageReward.pt",
        med_config=STAGING / "image_reward" / "med_config.json",
    )
    preprocess = clip_img_transform(224)
    clip_model, clip_pre = clip.load("ViT-B/32", device=device, jit=False)
    clip_model.eval()
    print("models_ready", flush=True)

    results = []
    t0 = time.time()
    for pinfo in PROMPTS:
        prompt = pinfo["text"]
        nouns = noun_phrases(prompt)
        grid_existing = SAMPLES / f"{pinfo['id']}_grid.png"
        if grid_existing.exists() and not force and pinfo["id"] != "bird_bear":
            # bird_bear may exist from N=12 run; allow reuse when BON_REUSE=1
            pass
        if grid_existing.exists() and __import__("os").environ.get("BON_REUSE", "1") == "1" and not force:
            print(f"=== skip existing {pinfo['id']} ===", flush=True)
            continue
        print(f"=== {pinfo['id']} nouns={nouns} ===", flush=True)
        cands = []
        for k in range(n_candidates):
            g = torch.Generator(device=device)
            id_salt = sum(ord(c) for c in pinfo["id"]) * 97
            g.manual_seed(master_seed + id_salt + k)
            z = torch.randn(1, 4, 64, 64, device=device, dtype=dtype, generator=g)
            g2 = torch.Generator(device=device).manual_seed(master_seed + id_salt + k)
            with torch.inference_mode():
                img_t = pipe.apply(
                    latents=z,
                    prompt=prompt,
                    num_inference_steps=1,
                    guidance_scale=0.0,
                    generator=g2,
                )
            from diffusers import DiffusionPipeline

            pil = DiffusionPipeline.numpy_to_pil(img_t.detach().float().cpu().permute(0, 2, 3, 1).numpy())[0]
            ir = ir_score(reward, img_t, prompt, preprocess)
            full_clip = clip_scores(clip_model, clip_pre, pil, [prompt], device)[0]
            noun_sims = clip_scores(clip_model, clip_pre, pil, nouns, device)
            noun_min = min(noun_sims) if noun_sims else full_clip
            noun_prod = 1.0
            for s in noun_sims:
                noun_prod *= max(s, 1e-6)
            path = SAMPLES / f"{pinfo['id']}_cand{k:02d}.png"
            pil.save(path)
            cands.append(
                {
                    "k": k,
                    "ir": ir,
                    "clip_full": full_clip,
                    "noun_sims": noun_sims,
                    "noun_min": noun_min,
                    "noun_prod": noun_prod,
                    "path": str(path.relative_to(ROOT)),
                    "pil": pil,
                }
            )
            print(
                f"  cand{k}: IR={ir:.3f} clip={full_clip:.3f} noun_min={noun_min:.3f} sims={noun_sims}",
                flush=True,
            )

        # identity = cand0 for reporting baseline seed
        identity = cands[0]
        pick_ir = max(cands, key=lambda c: c["ir"])
        pick_clip = max(cands, key=lambda c: c["clip_full"])
        pick_noun = max(cands, key=lambda c: c["noun_min"])
        pick_prod = max(cands, key=lambda c: c["noun_prod"])

        grid = stitch(
            f"{pinfo['id']}: {prompt}",
            [
                (f"id/k0 IR={identity['ir']:.2f}", identity["pil"]),
                (f"BoN-IR k{pick_ir['k']} {pick_ir['ir']:.2f}", pick_ir["pil"]),
                (f"BoN-CLIP k{pick_clip['k']} {pick_clip['clip_full']:.2f}", pick_clip["pil"]),
                (f"BoN-nounMin k{pick_noun['k']} {pick_noun['noun_min']:.2f}", pick_noun["pil"]),
            ],
        )
        grid_path = SAMPLES / f"{pinfo['id']}_grid.png"
        grid.save(grid_path)

        row = {
            "id": pinfo["id"],
            "prompt": prompt,
            "nouns": nouns,
            "n_candidates": n_candidates,
            "identity_k": 0,
            "identity_ir": identity["ir"],
            "identity_clip": identity["clip_full"],
            "identity_noun_min": identity["noun_min"],
            "pick_ir": {"k": pick_ir["k"], "ir": pick_ir["ir"], "noun_min": pick_ir["noun_min"], "clip": pick_ir["clip_full"]},
            "pick_clip": {"k": pick_clip["k"], "ir": pick_clip["ir"], "noun_min": pick_clip["noun_min"], "clip": pick_clip["clip_full"]},
            "pick_noun_min": {
                "k": pick_noun["k"],
                "ir": pick_noun["ir"],
                "noun_min": pick_noun["noun_min"],
                "clip": pick_noun["clip_full"],
                "noun_sims": pick_noun["noun_sims"],
            },
            "pick_noun_prod": {
                "k": pick_prod["k"],
                "ir": pick_prod["ir"],
                "noun_min": pick_prod["noun_min"],
                "noun_prod": pick_prod["noun_prod"],
            },
            "delta_ir_vs_id": pick_ir["ir"] - identity["ir"],
            "delta_noun_min_vs_id": pick_noun["noun_min"] - identity["noun_min"],
            "grid": str(grid_path.relative_to(ROOT)),
        }
        # drop pils from serialized cands
        row["candidates"] = [{k: v for k, v in c.items() if k != "pil"} for c in cands]
        results.append(row)

    summary = {
        "schema": "enhancement-campaign-bon-v1",
        "ts": datetime.now(timezone.utc).isoformat(),
        "device": str(device),
        "n_candidates": n_candidates,
        "master_seed": master_seed,
        "mean_delta_ir": sum(r["delta_ir_vs_id"] for r in results) / len(results),
        "mean_delta_noun_min": sum(r["delta_noun_min_vs_id"] for r in results) / len(results),
        "frac_noun_min_improves": sum(1 for r in results if r["delta_noun_min_vs_id"] > 0) / len(results),
        "frac_ir_improves": sum(1 for r in results if r["delta_ir_vs_id"] > 0) / len(results),
        "not_equal_cat_blip": True,
        "results": results,
        "wall_sec": time.time() - t0,
    }
    (OUT / "bon_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k != "results"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
