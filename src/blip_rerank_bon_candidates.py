#!/usr/bin/env python3
"""Generate N SD-Turbo candidates, CLIP shortlist, BLIP slot-product rerank.

Targets weak binding (e.g. blue bear). Not Equal-cat 180 / not 0.6135.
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
BLIP_ROOT = ROOT / "data/external/T2I-CompBench/BLIPvqa_eval"
# ReNO `models` must win over BLIP's `models` package — only add BLIP_ROOT at BLIP load time.
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "notebooks" / "kaggle_short_reno_gate"))
sys.path.insert(0, str(RENO))

from models.RewardStableDiffusion import RewardStableDiffusion  # noqa: E402
from short_reno_gate_entry import ATTRIBUTE_SLOTS  # noqa: E402


@torch.no_grad()
def clip_sims(model, preprocess, pil: Image.Image, texts: list[str], device) -> list[float]:
    image = preprocess(pil).unsqueeze(0).to(device)
    tokens = clip.tokenize(list(texts), truncate=True).to(device)
    image_f = F.normalize(model.encode_image(image).float(), dim=-1)
    text_f = F.normalize(model.encode_text(tokens).float(), dim=-1)
    return [float(x) for x in (image_f @ text_f.T).squeeze(0).cpu()]


def load_blip(device: str):
    import os
    import yaml

    # Prefer BLIP package path only after SD generation is done.
    if str(BLIP_ROOT) not in sys.path:
        sys.path.insert(0, str(BLIP_ROOT))
    # Drop shadowed ReNO models module so blip_vqa can import.
    for key in list(sys.modules):
        if key == "models" or key.startswith("models."):
            del sys.modules[key]
    from models.blip_vqa import blip_vqa  # noqa: WPS433

    prev = Path.cwd()
    os.chdir(BLIP_ROOT)
    try:
        cfg = yaml.load(open("configs/vqa.yaml", "r"), Loader=yaml.Loader)
        model = blip_vqa(
            pretrained=cfg["pretrained"],
            image_size=cfg["image_size"],
            vit=cfg["vit"],
            vit_grad_ckpt=cfg["vit_grad_ckpt"],
            vit_ckpt_layer=cfg["vit_ckpt_layer"],
        )
    finally:
        os.chdir(prev)
    model = model.to(torch.device(device))
    model.eval()
    return model, cfg


def blip_yes(model, cfg, image_path: Path, question: str, device: str) -> float:
    from PIL import Image as PILImage
    from torchvision import transforms
    from torchvision.transforms.functional import InterpolationMode

    transform = transforms.Compose(
        [
            transforms.Resize(
                (cfg["image_size"], cfg["image_size"]), interpolation=InterpolationMode.BICUBIC
            ),
            transforms.ToTensor(),
            transforms.Normalize(
                (0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)
            ),
        ]
    )
    image = transform(PILImage.open(image_path).convert("RGB")).unsqueeze(0).to(device)
    with torch.no_grad():
        answer = model(image, [question], train=False, inference="vqa_prob")
    return float(answer[0])


def stitch(title: str, panels: list[tuple[str, Image.Image]]) -> Image.Image:
    w = sum(p.width for _, p in panels)
    h = max(p.height for _, p in panels) + 52
    canvas = Image.new("RGB", (w, h), "white")
    draw = ImageDraw.Draw(canvas)
    draw.text((8, 4), title[:200], fill="black")
    x = 0
    for label, img in panels:
        canvas.paste(img, (x, 48))
        draw.text((x + 4, h - 18), label[:48], fill="black")
        x += img.width
    return canvas


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt-id", default="color_val:136")
    ap.add_argument("--text", default="a brown bird and a blue bear")
    ap.add_argument("--n", type=int, default=32)
    ap.add_argument("--shortlist", type=int, default=8)
    ap.add_argument("--seed", type=int, default=20261202)
    ap.add_argument(
        "--out",
        type=Path,
        default=ROOT / "artifacts/reports/blip_rerank_bird_bear_2026-12-02",
    )
    ap.add_argument(
        "--device",
        default="auto",
        help="auto | cuda | mps | cpu — laptop NVIDIA: use cuda",
    )
    ap.add_argument(
        "--clip-device",
        default="cpu",
        help="Device for CLIP shortlist (default cpu to save VRAM)",
    )
    args = ap.parse_args()
    slots = list(ATTRIBUTE_SLOTS[args.prompt_id])
    out = args.out
    samples = out / "samples"
    samples.mkdir(parents=True, exist_ok=True)
    if args.device == "auto":
        if torch.cuda.is_available():
            device = torch.device("cuda")
        elif torch.backends.mps.is_available():
            device = torch.device("mps")
        else:
            device = torch.device("cpu")
    else:
        device = torch.device(args.device)
    clip_device = torch.device(args.clip_device)
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    t0 = time.time()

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
    print("sd_clip_ready", flush=True)

    from diffusers import DiffusionPipeline

    cands = []
    id_salt = sum(ord(c) for c in args.prompt_id) * 97
    for k in range(args.n):
        path = (samples / f"k{k:02d}.png").resolve()
        if path.exists():
            pil = Image.open(path).convert("RGB")
        else:
            g = torch.Generator(device=device).manual_seed(args.seed + id_salt + k)
            z = torch.randn(1, 4, 64, 64, device=device, dtype=dtype, generator=g)
            g2 = torch.Generator(device=device).manual_seed(args.seed + id_salt + k)
            with torch.inference_mode():
                img_t = pipe.apply(
                    latents=z,
                    prompt=args.text,
                    num_inference_steps=1,
                    guidance_scale=0.0,
                    generator=g2,
                )
            pil = DiffusionPipeline.numpy_to_pil(
                img_t.detach().float().cpu().permute(0, 2, 3, 1).numpy()
            )[0]
            pil.save(path)
            del z, g, g2, img_t
            if device.type == "mps" and (k + 1) % 2 == 0:
                torch.mps.empty_cache()
            elif device.type == "cuda" and (k + 1) % 4 == 0:
                torch.cuda.empty_cache()
        noun_sims = clip_sims(clip_model, clip_pre, pil, slots, clip_device)
        noun_min = min(noun_sims)
        noun_prod = 1.0
        for s in noun_sims:
            noun_prod *= max(float(s), 1e-8)
        try:
            rel = str(path.relative_to(ROOT.resolve()))
        except ValueError:
            rel = str(path)
        cands.append(
            {
                "k": k,
                "path": rel,
                "abs_path": str(path),
                "noun_sims": noun_sims,
                "noun_min": noun_min,
                "noun_product": noun_prod,
            }
        )
        print(f"k{k}: nmin={noun_min:.3f} nprod={noun_prod:.4f} {noun_sims}", flush=True)
        del pil

    # free SD before BLIP
    del pipe
    if device.type == "mps":
        torch.mps.empty_cache()
    elif device.type == "cuda":
        torch.cuda.empty_cache()

    identity = cands[0]
    clip_pick = max(cands, key=lambda c: c["noun_min"])
    prod_pick = max(cands, key=lambda c: c["noun_product"])
    # shortlist by noun_product then BLIP-rerank
    short = sorted(cands, key=lambda c: c["noun_product"], reverse=True)[: args.shortlist]
    print(f"blip_shortlist={[c['k'] for c in short]}", flush=True)
    # Prefer CPU BLIP on Mac — MPS + BLIP often jetsams mid-run.
    blip_device = "cpu"
    blip_model, blip_cfg = load_blip(blip_device)
    for c in short:
        probs = []
        img_path = Path(c["abs_path"])
        for slot in slots:
            p = blip_yes(blip_model, blip_cfg, img_path, f"{slot}?", blip_device)
            probs.append(p)
        prod = 1.0
        for p in probs:
            prod *= max(float(p), 1e-8)
        c["blip_slots"] = probs
        c["blip_product"] = prod
        print(f"  blip k{c['k']}: prod={prod:.4f} {probs}", flush=True)

    blip_pick = max(short, key=lambda c: c["blip_product"])
    # also BLIP-score identity for delta
    id_probs = [
        blip_yes(blip_model, blip_cfg, Path(identity["abs_path"]), f"{slot}?", blip_device)
        for slot in slots
    ]
    id_prod = 1.0
    for p in id_probs:
        id_prod *= max(float(p), 1e-8)
    identity["blip_slots"] = id_probs
    identity["blip_product"] = id_prod

    def _load(c: dict) -> Image.Image:
        return Image.open(c["abs_path"]).convert("RGB")

    samples.mkdir(parents=True, exist_ok=True)
    for name, pick in (
        ("identity", identity),
        ("clip_nounmin", clip_pick),
        ("clip_nounprod", prod_pick),
        ("blip_rerank", blip_pick),
    ):
        dest = (samples / f"{name}_best.png").resolve()
        _load(pick).save(dest)

    grid = stitch(
        f"{args.prompt_id}: {args.text}",
        [
            (f"id k0 blip={identity['blip_product']:.3f}", _load(identity)),
            (f"CLIP-nmin k{clip_pick['k']} {clip_pick['noun_min']:.2f}", _load(clip_pick)),
            (f"CLIP-nprod k{prod_pick['k']} {prod_pick['noun_product']:.3f}", _load(prod_pick)),
            (
                f"BLIP-rr k{blip_pick['k']} {blip_pick['blip_product']:.3f}",
                _load(blip_pick),
            ),
        ],
    )
    grid_path = (samples / "compare_grid.png").resolve()
    grid.save(grid_path)

    def slim(c):
        return {
            "k": c["k"],
            "noun_sims": c["noun_sims"],
            "noun_min": c["noun_min"],
            "noun_product": c["noun_product"],
            "blip_slots": c.get("blip_slots"),
            "blip_product": c.get("blip_product"),
            "path": c["path"],
        }

    root = ROOT.resolve()
    try:
        grid_rel = str(grid_path.relative_to(root))
    except ValueError:
        grid_rel = str(grid_path)
    summary = {
        "schema": "blip-rerank-bon-v1",
        "ts": datetime.now(timezone.utc).isoformat(),
        "prompt_id": args.prompt_id,
        "text": args.text,
        "slots": slots,
        "n": args.n,
        "shortlist": args.shortlist,
        "identity": slim(identity),
        "pick_clip_nounmin": slim(clip_pick),
        "pick_clip_nounprod": slim(prod_pick),
        "pick_blip_rerank": slim(blip_pick),
        "delta_blip_vs_id": blip_pick["blip_product"] - identity["blip_product"],
        "not_equal_cat_blip": True,
        "wall_sec": time.time() - t0,
        "grid": grid_rel,
    }
    out_abs = out.resolve()
    out_abs.mkdir(parents=True, exist_ok=True)
    (out_abs / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({k: summary[k] for k in summary if not k.startswith("pick") and k != "identity"}, indent=2))
    print("blip_pick", slim(blip_pick), flush=True)


if __name__ == "__main__":
    main()
