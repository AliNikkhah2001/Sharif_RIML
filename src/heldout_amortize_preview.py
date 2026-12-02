#!/usr/bin/env python3
"""Preview an amortize_tto checkpoint against the held-out equal-cat bar.

The bar is vqav9 Equal-cat BLIP-VQA: random 0.6135, teacher 0.7427, from
60 images times 3 categories. This script does not replace that score.

  python src/heldout_amortize_preview.py
      CPU only. Loads best.pt when it exists, writes per-pair latent MSE,
      a contact sheet of identity|TTO-best PNGs already on disk, and the
      question plan for a later BLIP-VQA probe.

  python src/heldout_amortize_preview.py --decode
      One unguided SD-Turbo step of z0, z_best, and the amortized latent.
      Refuses while short_tto_mps_experiment.py is alive: a second SD-Turbo
      shares unified memory with that job.

Official BLIP-VQA stays the CUDA script under data/external/T2I-CompBench.
This file does not download those weights and does not call spaCy.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts/heldout_amortize_preview"
CKPT = ROOT / "artifacts/amortize_tto_v2/best.pt"
AMORT_SUMMARY = ROOT / "artifacts/amortize_tto_v2/summary.json"
SMOKE_SUMMARY = ROOT / "artifacts/amortize_tto_smoke/summary.json"
VQA_SUMMARY = ROOT / "artifacts/kaggle_vqa_v9_primary/vqa_summary.json"
LATENT_DIR = ROOT / "artifacts/short_tto_mps_v2/images"
ENTRY = ROOT / "notebooks/kaggle_short_tto_priority/short_tto_entry.py"
BLIP_WEIGHTS = (
    ROOT / "data/external/blip/model_base_vqa_capfilt_large.pth",
    ROOT / "data/external/T2I-CompBench/BLIPvqa_eval/model_base_vqa_capfilt_large.pth",
)
RANDOM_EQUAL_CAT = 0.6135
TEACHER_EQUAL_CAT = 0.7427


def load_gate():
    spec = importlib.util.spec_from_file_location("short_tto_entry", ENTRY)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {ENTRY}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.assert_plan()
    return module.GATE_PROMPTS


def short_tto_pids() -> list[int]:
    out = subprocess.check_output(["ps", "-ax", "-o", "pid=,command="], text=True)
    pids = []
    for line in out.splitlines():
        if "short_tto_mps_experiment.py" in line:
            pids.append(int(line.split(None, 1)[0]))
    return pids


def equal_cat_from_summary() -> dict:
    payload = json.loads(VQA_SUMMARY.read_text())
    by = payload["by_category_method"]
    random_mean = sum(by[cat]["random"] for cat in ("color", "shape", "texture")) / 3
    teacher_mean = sum(by[cat]["teacher"] for cat in ("color", "shape", "texture")) / 3
    return {
        "published_random": RANDOM_EQUAL_CAT,
        "published_teacher": TEACHER_EQUAL_CAT,
        "recomputed_random": random_mean,
        "recomputed_teacher": teacher_mean,
        "source": str(VQA_SUMMARY.relative_to(ROOT)),
        "n_per_category": 60,
    }


def template_questions(text: str) -> dict:
    """Two-object template only. Prompts without a single ' and ' need spaCy."""
    if text.count(" and ") != 1:
        return {"questions": [], "extractor": "needs_official_spacy", "usable_for_product": False}
    left, right = text.split(" and ", 1)
    right = right.rstrip(".")
    if not left or not right or " " not in right.strip():
        return {"questions": [], "extractor": "needs_official_spacy", "usable_for_product": False}
    return {
        "questions": [f"{left}?", f"{right}?"],
        "extractor": "single_and_split_not_spacy",
        "usable_for_product": False,
        "note": "Not the official noun-chunk product. Do not compare this list to 0.6135.",
    }


def load_pairs() -> list[dict]:
    rows = []
    for path in sorted(LATENT_DIR.glob("*_latents.pt")):
        if path.name.endswith(".partial.pt") or ".partial." in path.name:
            continue
        import torch

        payload = torch.load(path, map_location="cpu", weights_only=False)
        stem = path.name[: -len("_latents.pt")]
        identity = LATENT_DIR / f"{stem}_identity.png"
        best = LATENT_DIR / f"{stem}_best.png"
        rows.append(
            {
                "stem": stem,
                "path": path,
                "prompt_id": payload.get("prompt_id"),
                "text": payload.get("prompt"),
                "z0": payload["z0"].float(),
                "z_best": payload["z_best"].float(),
                "identity_png": identity if identity.is_file() else None,
                "best_png": best if best.is_file() else None,
            }
        )
    return rows


def latent_rows(pairs: list[dict]) -> list[dict]:
    import torch

    sys.path.insert(0, str(ROOT / "src"))
    from amortize_tto_targets import ConvResidualHyperNoise

    ckpt = torch.load(CKPT, map_location="cpu", weights_only=False)
    model = ConvResidualHyperNoise()
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    rows = []
    with torch.no_grad():
        for pair in pairs:
            pred = model(pair["z0"])
            identity = float(torch.mean((pair["z0"] - pair["z_best"]) ** 2))
            pred_mse = float(torch.mean((pred - pair["z_best"]) ** 2))
            rows.append(
                {
                    "stem": pair["stem"],
                    "prompt_id": pair["prompt_id"],
                    "text": pair["text"],
                    "identity_mse": identity,
                    "amortized_mse": pred_mse,
                    "beats_identity": pred_mse < identity,
                    "relative_improvement": (identity - pred_mse) / max(identity, 1e-12),
                    "questions": template_questions(pair["text"] or ""),
                }
            )
    return rows


def smoke_block() -> dict | None:
    if not SMOKE_SUMMARY.is_file():
        return None
    smoke = json.loads(SMOKE_SUMMARY.read_text())
    current = json.loads(AMORT_SUMMARY.read_text()) if AMORT_SUMMARY.is_file() else None
    return {
        "smoke_n_pairs": smoke["n_pairs"],
        "smoke_identity_val_mse": smoke["identity_val_mse"],
        "smoke_best_val_mse": smoke["best_val_mse"],
        "smoke_relative_improvement": smoke["relative_improvement"],
        "v2": None
        if current is None
        else {
            "n_pairs": current["n_pairs"],
            "n_train": current["n_train"],
            "n_val": current["n_val"],
            "identity_val_mse": current["identity_val_mse"],
            "best_val_mse": current["best_val_mse"],
            "best_epoch": current["best_epoch"],
            "relative_improvement": current["relative_improvement"],
            "split": current.get("split"),
            "code_version": current.get("code_version"),
            "in_sample": bool(current.get("in_sample", current["n_pairs"] < 4)),
        },
    }


def contact_sheet(pairs: list[dict], dest: Path) -> str | None:
    panels = []
    for pair in pairs:
        if pair["identity_png"] is None or pair["best_png"] is None:
            continue
        left = Image.open(pair["identity_png"]).convert("RGB")
        right = Image.open(pair["best_png"]).convert("RGB")
        height = min(left.height, right.height)
        left = left.resize((left.width * height // left.height, height))
        right = right.resize((right.width * height // right.height, height))
        title = Image.new("RGB", (left.width + right.width, 36), "white")
        draw = ImageDraw.Draw(title)
        label = f"{pair['stem']} {pair['prompt_id']}: {pair['text']}"
        draw.text((8, 4), label[:180], fill="black")
        draw.text((8, 18), "left identity, right ImageReward TTO best", fill="black")
        block = Image.new("RGB", (title.width, title.height + height), "white")
        block.paste(title, (0, 0))
        block.paste(left, (0, title.height))
        block.paste(right, (left.width, title.height))
        panels.append(block)
    if not panels:
        return None
    sheet = Image.new("RGB", (panels[0].width, sum(p.height for p in panels)), "white")
    y = 0
    for panel in panels:
        sheet.paste(panel, (0, y))
        y += panel.height
    dest.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(dest)
    return str(dest.relative_to(ROOT))


def blip_weight() -> str | None:
    for path in BLIP_WEIGHTS:
        if path.is_file():
            return str(path.relative_to(ROOT))
    return None


def write_plan(pairs: list[dict]) -> dict:
    gate = load_gate()
    have = {row["prompt_id"] for row in pairs}
    metrics = latent_rows(pairs) if CKPT.is_file() and pairs else []
    pids = short_tto_pids()
    contact = contact_sheet(pairs, OUT / "tto_identity_best_contact.png")
    plan = {
        "schema": "heldout-amortize-preview-v1",
        "ts": datetime.now(timezone.utc).isoformat(),
        "held_out_vqa": False,
        "clears_random_0_6135": False,
        "why_not_the_gate": (
            "Equal-cat BLIP-VQA is the mean of three category means, each over "
            "60 official images. A latent MSE on the pairs saved so far is not that score."
        ),
        "equal_cat": equal_cat_from_summary(),
        "checkpoint": str(CKPT.relative_to(ROOT)) if CKPT.is_file() else None,
        "checkpoint_epoch": None,
        "short_tto_pids": pids,
        "decode": "deferred_mps_busy" if pids else ("ready" if CKPT.is_file() else "waiting_for_checkpoint"),
        "blip_vqa_weights": blip_weight(),
        "blip_vqa_status": "weights_not_local" if blip_weight() is None else "weights_present_not_run",
        "official_vqa_script": "data/external/T2I-CompBench/BLIPvqa_eval/BLIP_vqa.py",
        "gate_prompts": [
            {
                "prompt_id": row["prompt_id"],
                "category": row["category"],
                "text": row["text"],
                "latent_saved": row["prompt_id"] in have,
                "questions": template_questions(row["text"]),
            }
            for row in gate
        ],
        "n_gate_prompts": len(gate),
        "n_latents": len(pairs),
        "pair_latent_mse": metrics,
        "vs_smoke": smoke_block(),
        "contact_sheet": contact,
        "next_decode": (
            "After short_tto_mps_v2 exits, run "
            "python src/heldout_amortize_preview.py --decode"
        ),
    }
    if CKPT.is_file():
        import torch

        plan["checkpoint_epoch"] = int(torch.load(CKPT, map_location="cpu", weights_only=False)["epoch"])
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    return plan


def decode() -> dict:
    pids = short_tto_pids()
    if pids:
        payload = {
            "schema": "heldout-amortize-preview-decode-v1",
            "ts": datetime.now(timezone.utc).isoformat(),
            "status": "deferred_mps_busy",
            "short_tto_pids": pids,
            "held_out_vqa": False,
            "clears_random_0_6135": False,
        }
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / "decode_status.json").write_text(json.dumps(payload, indent=2) + "\n")
        print(json.dumps(payload, indent=2), flush=True)
        return payload
    if not CKPT.is_file():
        raise SystemExit("no amortize checkpoint")
    import sys as _sys
    import time

    import torch
    from diffusers import DiffusionPipeline

    staging = ROOT / "data/raw/reno-staging"
    _sys.path.insert(0, str(staging / "reno"))
    _sys.path.insert(0, str(ROOT / "src"))
    from amortize_tto_targets import ConvResidualHyperNoise
    from models.RewardStableDiffusion import RewardStableDiffusion

    pairs = load_pairs()
    ckpt = torch.load(CKPT, map_location="cpu", weights_only=False)
    model = ConvResidualHyperNoise()
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    pipe = RewardStableDiffusion.from_pretrained(
        str(staging / "sd_turbo"),
        local_files_only=True,
        torch_dtype=torch.float32,
        variant="fp16",
        safety_checker=None,
        requires_safety_checker=False,
    )
    pipe = pipe.to("cpu")
    pipe.set_progress_bar_config(disable=True)
    images = OUT / "decoded"
    images.mkdir(parents=True, exist_ok=True)
    rows = []
    for pair in pairs:
        with torch.no_grad():
            pred = model(pair["z0"])
        for name, latent in (("identity", pair["z0"]), ("tto_best", pair["z_best"]), ("amortized", pred)):
            started = time.time()
            image = pipe.apply(
                latents=latent.to(dtype=torch.float32),
                prompt=pair["text"],
                num_inference_steps=1,
                guidance_scale=0.0,
                generator=torch.Generator(device="cpu").manual_seed(2718),
            )
            arr = image.detach().float().cpu().permute(0, 2, 3, 1).numpy()
            pil = DiffusionPipeline.numpy_to_pil(arr)[0]
            rel = images / f"{pair['stem']}_{name}.png"
            pil.save(rel)
            rows.append({"stem": pair["stem"], "prompt_id": pair["prompt_id"], "which": name, "png": str(rel.relative_to(ROOT)), "sec": time.time() - started})
            print(f"decoded {rel.name}", flush=True)
    payload = {
        "schema": "heldout-amortize-preview-decode-v1",
        "ts": datetime.now(timezone.utc).isoformat(),
        "status": "decoded",
        "held_out_vqa": False,
        "clears_random_0_6135": False,
        "rows": rows,
    }
    (OUT / "decode_status.json").write_text(json.dumps(payload, indent=2) + "\n")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--decode", action="store_true")
    args = parser.parse_args()
    if args.decode:
        decode()
        return
    plan = write_plan(load_pairs())
    brief = {
        "n_latents": plan["n_latents"],
        "checkpoint_epoch": plan["checkpoint_epoch"],
        "decode": plan["decode"],
        "clears_random_0_6135": False,
        "pair_latent_mse": plan["pair_latent_mse"],
        "vs_smoke": plan["vs_smoke"],
        "contact_sheet": plan["contact_sheet"],
        "blip_vqa_status": plan["blip_vqa_status"],
    }
    print(json.dumps(brief, indent=2), flush=True)


if __name__ == "__main__":
    main()
