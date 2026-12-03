#!/usr/bin/env python3
"""BLIP slot-product scorer for massive campaign (run under .venv-blip / transformers 4.49)."""
from __future__ import annotations

import os
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BLIP_ROOT = ROOT / "data/external/T2I-CompBench/BLIPvqa_eval"
LOCAL_WEIGHT = ROOT / "data/external/blip/model_base_vqa_capfilt_large.pth"


def load_blip(device: str):
    import contextlib
    import io
    import os
    import warnings

    import torch
    import yaml

    if str(BLIP_ROOT) not in sys.path:
        sys.path.insert(0, str(BLIP_ROOT))
    for key in list(sys.modules):
        if key == "models" or key.startswith("models."):
            del sys.modules[key]
    from models.blip_vqa import blip_vqa  # noqa: WPS433

    # Keep hashed configs/vqa.yaml pristine (Equal-cat dry-run expects Google URL).
    # Always load the local checkpoint for campaign scoring.
    weight = str(LOCAL_WEIGHT)
    if not LOCAL_WEIGHT.is_file():
        raise FileNotFoundError(f"missing local BLIP weight: {LOCAL_WEIGHT}")

    prev = Path.cwd()
    os.chdir(BLIP_ROOT)
    try:
        cfg = yaml.load(open("configs/vqa.yaml", "r"), Loader=yaml.Loader)
        cfg = dict(cfg)
        cfg["pretrained"] = weight
        # blip_vqa prints "load checkpoint from ..." to stdout — silence for server IPC.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with contextlib.redirect_stdout(io.StringIO()):
                model = blip_vqa(
                    pretrained=weight,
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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--request", type=Path, required=True)
    ap.add_argument("--response", type=Path, required=True)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    req = json.loads(args.request.read_text())
    slots = list(req["slots"])
    model, cfg = load_blip(args.device)
    out_items = []
    for item in req["items"]:
        path = Path(item["path"])
        probs = [blip_yes(model, cfg, path, f"{slot}?", args.device) for slot in slots]
        prod = 1.0
        for p in probs:
            prod *= max(float(p), 1e-8)
        out_items.append(
            {
                "k": item["k"],
                "path": item["path"],
                "blip_slots": probs,
                "blip_product": prod,
            }
        )
    args.response.parent.mkdir(parents=True, exist_ok=True)
    args.response.write_text(
        json.dumps({"slots": slots, "items": out_items, "not_equal_cat_blip": True}, indent=2)
        + "\n"
    )


if __name__ == "__main__":
    main()
