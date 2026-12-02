#!/usr/bin/env python3
"""Attribute-decomposed BLIP questions vs compound slot questions.

Compares identity vs BLIP-rr best PNGs for bird/bear using:
  compound: "brown bird?" / "blue bear?"
  decomposed: presence + color separately, then product/min.

Not Equal-cat 180 / not 0.6135.
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BLIP_ROOT = ROOT / "data/external/T2I-CompBench/BLIPvqa_eval"
OUT = ROOT / "artifacts/reports/blip_attr_decompose_bird_2026-12-02"

sys.path.insert(0, str(ROOT / "src"))


def load_blip(device: str = "cpu"):
    import os
    import yaml
    import torch

    if str(BLIP_ROOT) not in sys.path:
        sys.path.insert(0, str(BLIP_ROOT))
    for key in list(sys.modules):
        if key == "models" or key.startswith("models."):
            del sys.modules[key]
    from models.blip_vqa import blip_vqa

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
    import torch
    from PIL import Image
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
    image = transform(Image.open(image_path).convert("RGB")).unsqueeze(0).to(device)
    with torch.no_grad():
        answer = model(image, [question], train=False, inference="vqa_prob")
    return float(answer[0])


def score_pack(model, cfg, path: Path, device: str) -> dict:
    compound = {
        "brown bird?": blip_yes(model, cfg, path, "brown bird?", device),
        "blue bear?": blip_yes(model, cfg, path, "blue bear?", device),
    }
    decomp = {
        "a bird?": blip_yes(model, cfg, path, "a bird?", device),
        "a brown bird?": blip_yes(model, cfg, path, "a brown bird?", device),
        "is the bird brown?": blip_yes(model, cfg, path, "is the bird brown?", device),
        "a bear?": blip_yes(model, cfg, path, "a bear?", device),
        "a blue bear?": blip_yes(model, cfg, path, "a blue bear?", device),
        "is the bear blue?": blip_yes(model, cfg, path, "is the bear blue?", device),
    }
    c_prod = max(compound["brown bird?"], 1e-8) * max(compound["blue bear?"], 1e-8)
    # decomposed binding: need bird+brown AND bear+blue
    bird_bind = min(decomp["a bird?"], decomp["a brown bird?"], decomp["is the bird brown?"])
    bear_bind = min(decomp["a bear?"], decomp["a blue bear?"], decomp["is the bear blue?"])
    d_prod = max(bird_bind, 1e-8) * max(bear_bind, 1e-8)
    return {
        "path": str(path),
        "compound": compound,
        "compound_product": c_prod,
        "decomposed": decomp,
        "decomp_bird_bind_min": bird_bind,
        "decomp_bear_bind_min": bear_bind,
        "decomp_product": d_prod,
    }


def main() -> None:
    id_png = ROOT / "artifacts/reports/blip_rerank_bird_bear_n32_fresh_2026-12-02/samples/identity_best.png"
    rr_png = ROOT / "artifacts/reports/blip_rerank_bird_bear_n32_fresh_2026-12-02/samples/blip_rerank_best.png"
    if not id_png.exists() or not rr_png.exists():
        raise SystemExit(f"missing PNGs: {id_png.exists()} {rr_png.exists()}")
    OUT.mkdir(parents=True, exist_ok=True)
    device = "cpu"
    model, cfg = load_blip(device)
    rows = {
        "identity": score_pack(model, cfg, id_png, device),
        "blip_rr": score_pack(model, cfg, rr_png, device),
    }
    summary = {
        "schema": "blip-attr-decompose-v1",
        "ts": datetime.now(timezone.utc).isoformat(),
        "prompt": "a brown bird and a blue bear",
        "not_equal_cat_blip": True,
        "delta_compound_product": rows["blip_rr"]["compound_product"] - rows["identity"]["compound_product"],
        "delta_decomp_product": rows["blip_rr"]["decomp_product"] - rows["identity"]["decomp_product"],
        "rows": rows,
        "note": (
            "If decomposed 'is the bear blue?' stays low while compound 'blue bear?' is high, "
            "suspect attribute gaming / leakage."
        ),
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    lines = [
        "# Attribute-decomposed BLIP probe — bird/bear\n\n",
        f"_Generated {summary['ts']}_\n\n",
        "**Not** Equal-cat. Identity vs N=32 BLIP-rr best.\n\n",
        f"| | compound product | decomp product |\n|---|---:|---:|\n",
        f"| identity | {rows['identity']['compound_product']:.4f} | {rows['identity']['decomp_product']:.4f} |\n",
        f"| BLIP-rr | {rows['blip_rr']['compound_product']:.4f} | {rows['blip_rr']['decomp_product']:.4f} |\n",
        f"| Δ | {summary['delta_compound_product']:+.4f} | {summary['delta_decomp_product']:+.4f} |\n\n",
        "## Decomposed slots (BLIP-rr)\n\n",
    ]
    for k, v in rows["blip_rr"]["decomposed"].items():
        lines.append(f"- `{k}` → **{v:.3f}**\n")
    lines.append("\n## Compound (BLIP-rr)\n\n")
    for k, v in rows["blip_rr"]["compound"].items():
        lines.append(f"- `{k}` → **{v:.3f}**\n")
    (OUT / "REPORT.md").write_text("".join(lines))
    print(json.dumps({k: summary[k] for k in summary if k != "rows"}, indent=2))


if __name__ == "__main__":
    main()
