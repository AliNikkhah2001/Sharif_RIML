#!/usr/bin/env python3
"""Persistent BLIP slot-product server (stdin/stdout JSON lines). Run under .venv-blip.

Stdout is JSON-only. Load chatter and transformers warnings go to stderr.
"""
from __future__ import annotations

import json
import os
import sys
import warnings
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from massive_clear_feat_blip_score import blip_yes, load_blip  # noqa: E402


def main() -> None:
    device = os.environ.get("RIML_BLIP_DEVICE", "cpu")
    model, cfg = load_blip(device)
    sys.stdout.write(json.dumps({"ready": True, "device": device}) + "\n")
    sys.stdout.flush()
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        req = json.loads(line)
        if req.get("cmd") == "quit":
            sys.stdout.write(json.dumps({"bye": True}) + "\n")
            sys.stdout.flush()
            break
        slots = list(req["slots"])
        out_items = []
        for item in req["items"]:
            path = Path(item["path"])
            probs = [blip_yes(model, cfg, path, f"{slot}?", device) for slot in slots]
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
        sys.stdout.write(
            json.dumps({"slots": slots, "items": out_items, "not_equal_cat_blip": True}) + "\n"
        )
        sys.stdout.flush()


if __name__ == "__main__":
    main()
