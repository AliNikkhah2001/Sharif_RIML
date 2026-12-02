#!/usr/bin/env python3
"""Elephant/cricket: aug-prompt generation, score original CompBench slots.

Not Equal-cat. Prior N=32 BLIP↑ but cricket Read fail-closed (blob).
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import clip
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
STAGING = ROOT / "data/raw/reno-staging"
RENO = STAGING / "reno"
OUT = ROOT / "artifacts/reports/blip_rerank_cricket_augprompt_n24_2026-12-02"

sys.path.insert(0, str(RENO))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "notebooks" / "kaggle_short_reno_gate"))

from blip_attr_decompose_probe import blip_yes, load_blip  # noqa: E402
from models.RewardStableDiffusion import RewardStableDiffusion  # noqa: E402
from short_reno_gate_entry import ATTRIBUTE_SLOTS  # noqa: E402


def main() -> None:
    from diffusers import DiffusionPipeline

    samples = OUT / "samples"
    samples.mkdir(parents=True, exist_ok=True)
    pid = "shape_val:96"
    text_gen = (
        "a huge African elephant standing in grass next to a tiny realistic "
        "cricket insect with long antennae, clearly separate and small"
    )
    slots = list(ATTRIBUTE_SLOTS[pid])
    n = 24
    seed = 20261202
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    pipe = RewardStableDiffusion.from_pretrained(
        str(STAGING / "sd_turbo"),
        local_files_only=True,
        torch_dtype=torch.float32,
        variant="fp16",
        safety_checker=None,
        requires_safety_checker=False,
    ).to(device)
    pipe.set_progress_bar_config(disable=True)
    clip_m, clip_pre = clip.load("ViT-B/32", device="cpu", jit=False)
    clip_m.eval()
    print("sd_ready", flush=True)
    id_salt = sum(ord(c) for c in pid) * 97
    cands = []
    for k in range(n):
        g = torch.Generator(device=device).manual_seed(seed + id_salt + 2000 + k)
        z = torch.randn(1, 4, 64, 64, device=device, dtype=torch.float32, generator=g)
        g2 = torch.Generator(device=device).manual_seed(seed + id_salt + 2000 + k)
        with torch.inference_mode():
            img = pipe.apply(
                latents=z,
                prompt=text_gen,
                num_inference_steps=1,
                guidance_scale=0.0,
                generator=g2,
            )
        pil = DiffusionPipeline.numpy_to_pil(
            img.detach().float().cpu().permute(0, 2, 3, 1).numpy()
        )[0]
        path = (samples / f"k{k:02d}.png").resolve()
        pil.save(path)
        image = clip_pre(pil).unsqueeze(0)
        tok = clip.tokenize(slots, truncate=True)
        with torch.no_grad():
            im = F.normalize(clip_m.encode_image(image).float(), dim=-1)
            tx = F.normalize(clip_m.encode_text(tok).float(), dim=-1)
            sims = (im @ tx.T).squeeze(0).tolist()
        cands.append({"k": k, "path": str(path), "noun_sims": sims, "noun_min": min(sims)})
        print(f"k{k} nmin={min(sims):.3f}", flush=True)
        if device.type == "mps" and k % 4 == 3:
            torch.mps.empty_cache()
    del pipe
    if device.type == "mps":
        torch.mps.empty_cache()

    short = sorted(cands, key=lambda c: c["noun_min"], reverse=True)[:8]
    blip, cfg = load_blip("cpu")
    for c in short + [cands[0]]:
        if "blip_product" in c:
            continue
        probs = [blip_yes(blip, cfg, Path(c["path"]), f"{s}?", "cpu") for s in slots]
        sep = blip_yes(
            blip,
            cfg,
            Path(c["path"]),
            "is there a small cricket insect separate from the elephant?",
            "cpu",
        )
        c["blip_slots"] = probs
        c["blip_product"] = max(probs[0], 1e-8) * max(probs[1], 1e-8)
        c["sep"] = sep
        c["clarity"] = c["blip_product"] * max(sep, 1e-8)
        print(f"blip k{c['k']} prod={c['blip_product']:.3f} sep={sep:.3f}", flush=True)

    id0 = cands[0]
    pick = max(short, key=lambda c: c["clarity"])
    panels = [
        ("identity", Image.open(id0["path"])),
        (f"aug-clarity k{pick['k']}", Image.open(pick["path"])),
    ]
    panels = [(lab, im.convert("RGB").resize((384, 384))) for lab, im in panels]
    w = sum(im.width for _, im in panels)
    h = panels[0][1].height + 56
    canvas = Image.new("RGB", (w, h), "white")
    draw = ImageDraw.Draw(canvas)
    draw.text((8, 6), "cricket AUG prompt → score original slots+sep", fill="black")
    x = 0
    for lab, im in panels:
        canvas.paste(im, (x, 40))
        draw.text((x + 4, h - 18), lab[:42], fill="black")
        x += im.width
    canvas.save(samples / "compare_grid.png")
    Image.open(pick["path"]).save(samples / "clarity_best.png")
    Image.open(id0["path"]).save(samples / "identity_best.png")
    summary = {
        "schema": "cricket-augprompt-bon-v1",
        "prompt_id": pid,
        "text_gen": text_gen,
        "slots": slots,
        "n": n,
        "id_product": id0["blip_product"],
        "id_sep": id0.get("sep"),
        "pick_k": pick["k"],
        "pick_product": pick["blip_product"],
        "pick_sep": pick["sep"],
        "pick_clarity": pick["clarity"],
        "delta_product": pick["blip_product"] - id0["blip_product"],
        "delta_sep": pick["sep"] - id0.get("sep", 0),
        "not_equal_cat_blip": True,
        "ts": datetime.now(timezone.utc).isoformat(),
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
