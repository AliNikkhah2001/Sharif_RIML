#!/usr/bin/env python3
"""CompBench-style Disentangled BLIP-VQA probe on identity vs noun-min PNGs.

Uses official T2I-CompBench BLIP VQA weights and yes-probability product over
ATTRIBUTE_SLOTS. This is a **binding probe**, not the full Equal-cat 180 protocol.
Official Equal-cat still requires CUDA gate + full BLIP eval after Dec5.

Hardcoded CUDA in upstream BLIP_vqa / train_vqa_func is overridden here so MPS
can be attempted; if load/inference fails, exit with blocked status (fail closed).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BLIP_ROOT = ROOT / "data/external/T2I-CompBench/BLIPvqa_eval"
sys.path.insert(0, str(ROOT / "notebooks" / "kaggle_short_reno_gate"))
sys.path.insert(0, str(BLIP_ROOT))

from short_reno_gate_entry import ATTRIBUTE_SLOTS, GATE_PROMPTS  # noqa: E402

DEFAULT_PAIRS = [
    {
        "prompt_id": "color_val:136",
        "identity": ROOT
        / "artifacts/reports/noun_min_bon_gate_nouns_2026-12-02/samples/color_val_136_k00.png",
        "nounmin": ROOT
        / "artifacts/reports/noun_min_bon_gate_nouns_2026-12-02/samples/color_val_136_nounmin_best.png",
    },
    {
        "prompt_id": "shape_val:83",
        "identity": ROOT
        / "artifacts/reports/noun_min_bon_gate_nouns_2026-12-02/samples/shape_val_83_k00.png",
        "nounmin": ROOT
        / "artifacts/reports/noun_min_bon_gate_nouns_2026-12-02/samples/shape_val_83_nounmin_best.png",
    },
    {
        "prompt_id": "shape_val:181",
        "identity": ROOT
        / "artifacts/reports/noun_min_bon_gate_nouns_2026-12-02/samples/shape_val_181_k00.png",
        "nounmin": ROOT
        / "artifacts/reports/noun_min_bon_gate_nouns_2026-12-02/samples/shape_val_181_nounmin_best.png",
    },
    {
        "prompt_id": "texture_val:15",
        "identity": ROOT
        / "artifacts/reports/noun_min_bon_all_gate_2026-12-02/samples/texture_val_15_k00.png",
        "nounmin": ROOT
        / "artifacts/reports/noun_min_bon_all_gate_2026-12-02/samples/texture_val_15_nounmin_best.png",
    },
    {
        "prompt_id": "texture_val:132",
        "identity": ROOT
        / "artifacts/reports/noun_min_bon_all_gate_2026-12-02/samples/texture_val_132_k00.png",
        "nounmin": ROOT
        / "artifacts/reports/noun_min_bon_all_gate_2026-12-02/samples/texture_val_132_nounmin_best.png",
    },
]


def _pick_device(prefer: str | None) -> str:
    import torch

    if prefer:
        return prefer
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_blip(device: str):
    import torch
    import yaml
    from models.blip_vqa import blip_vqa

    os.chdir(BLIP_ROOT)
    cfg = yaml.load(open("configs/vqa.yaml", "r"), Loader=yaml.Loader)
    model = blip_vqa(
        pretrained=cfg["pretrained"],
        image_size=cfg["image_size"],
        vit=cfg["vit"],
        vit_grad_ckpt=cfg["vit_grad_ckpt"],
        vit_ckpt_layer=cfg["vit_ckpt_layer"],
    )
    model = model.to(torch.device(device))
    model.eval()
    return model, cfg


def yes_prob(model, cfg, image_path: Path, question: str, device: str) -> float:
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
    # Official dataloader passes a batch of question strings.
    with torch.no_grad():
        answer = model(image, [question], train=False, inference="vqa_prob")
    # vqa_prob returns list[str] of formatted floats
    if isinstance(answer, list):
        val = answer[0]
        if isinstance(val, dict) and "answer" in val:
            return float(val["answer"])
        return float(val)
    if torch.is_tensor(answer):
        return float(answer.detach().cpu().reshape(-1)[0])
    return float(answer)


def slot_product(model, cfg, image_path: Path, slots: tuple[str, ...], device: str) -> dict:
    probs = []
    for slot in slots:
        q = f"{slot}?"
        p = yes_prob(model, cfg, image_path, q, device)
        probs.append({"slot": slot, "question": q, "yes_prob": p})
    prod = 1.0
    for row in probs:
        prod *= max(float(row["yes_prob"]), 1e-8)
    return {"slots": probs, "product": prod}


def main() -> None:
    # late import so decorator works when torch present
    global torch
    import torch

    ap = argparse.ArgumentParser()
    ap.add_argument("--device", type=str, default=None)
    ap.add_argument(
        "--out",
        type=Path,
        default=ROOT / "artifacts/reports/local_blip_slot_probe_2026-12-02",
    )
    args = ap.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    device = _pick_device(args.device)
    status = {
        "schema": "local-blip-slot-probe-v1",
        "ts": datetime.now(timezone.utc).isoformat(),
        "device": device,
        "not_equal_cat_full_protocol": True,
        "random_equal_cat_bar": 0.6135,
        "pairs": [],
        "blocked": False,
        "error": None,
    }
    try:
        model, cfg = load_blip(device)
        rows = []
        for pair in DEFAULT_PAIRS:
            pid = pair["prompt_id"]
            slots = ATTRIBUTE_SLOTS[pid]
            if not pair["identity"].is_file() or not pair["nounmin"].is_file():
                rows.append({"prompt_id": pid, "skipped": True, "reason": "missing png"})
                continue
            id_score = slot_product(model, cfg, pair["identity"], slots, device)
            nm_score = slot_product(model, cfg, pair["nounmin"], slots, device)
            rows.append(
                {
                    "prompt_id": pid,
                    "text": next(r["text"] for r in GATE_PROMPTS if r["prompt_id"] == pid),
                    "slots": list(slots),
                    "identity": id_score,
                    "nounmin": nm_score,
                    "delta_product": nm_score["product"] - id_score["product"],
                    "nounmin_wins": nm_score["product"] > id_score["product"],
                }
            )
            print(
                f"{pid}: id={id_score['product']:.4f} nounmin={nm_score['product']:.4f} "
                f"Δ={nm_score['product']-id_score['product']:+.4f}",
                flush=True,
            )
        scored = [r for r in rows if not r.get("skipped")]
        status["pairs"] = rows
        if scored:
            status["mean_delta_product"] = sum(r["delta_product"] for r in scored) / len(scored)
            status["frac_nounmin_wins"] = sum(1 for r in scored if r["nounmin_wins"]) / len(scored)
        (out / "summary.json").write_text(json.dumps(status, indent=2) + "\n")
        print(json.dumps({k: status[k] for k in status if k != "pairs"}, indent=2), flush=True)
    except Exception as exc:  # fail closed
        status["blocked"] = True
        status["error"] = f"{type(exc).__name__}: {exc}"
        (out / "summary.json").write_text(json.dumps(status, indent=2) + "\n")
        print(json.dumps(status, indent=2), flush=True)
        raise SystemExit(2) from exc


if __name__ == "__main__":
    main()
