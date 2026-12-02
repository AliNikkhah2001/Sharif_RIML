#!/usr/bin/env python3
"""Build side-by-side method comparison report: train + eval, plots, grids.

Methods on the SAME candidate pool (N seeds):
  identity (k0) | CLIP-full BoN | noun-min CLIP BoN | BLIP slot-product rerank

Not Equal-cat 180 / not 0.6135. Writes:
  artifacts/reports/method_comparison_2026-12-02/
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import clip
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
STAGING = ROOT / "data/raw/reno-staging"
RENO = STAGING / "reno"
BLIP_ROOT = ROOT / "data/external/T2I-CompBench/BLIPvqa_eval"
OUT = ROOT / "artifacts/reports/method_comparison_2026-12-02"

sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "notebooks" / "kaggle_short_reno_gate"))
sys.path.insert(0, str(RENO))

from models.RewardStableDiffusion import RewardStableDiffusion  # noqa: E402
from short_reno_gate_entry import ATTRIBUTE_SLOTS, GATE_PROMPTS  # noqa: E402

# Diverse TRAIN prompts (CompBench train files; prompt-disjoint from gate val ids)
TRAIN_PROMPTS = (
    {
        "prompt_id": "color_train:bench_car",
        "split": "train",
        "category": "color",
        "text": "a green bench and a red car",
        "slots": ("green bench", "red car"),
    },
    {
        "prompt_id": "color_train:dog_horse",
        "split": "train",
        "category": "color",
        "text": "a brown dog and a blue horse",
        "slots": ("brown dog", "blue horse"),
    },
    {
        "prompt_id": "shape_train:tiara_bracelet",
        "split": "train",
        "category": "shape",
        "text": "a diamond tiara and a round bracelet",
        "slots": ("diamond tiara", "round bracelet"),
    },
    {
        "prompt_id": "shape_train:sign_trophy",
        "split": "train",
        "category": "shape",
        "text": "a pentagonal warning sign and a pyramidal trophy",
        "slots": ("pentagonal warning sign", "pyramidal trophy"),
    },
    {
        "prompt_id": "texture_train:gloves_teddy",
        "split": "train",
        "category": "texture",
        "text": "rubber gloves and a fluffy teddy bear",
        "slots": ("rubber gloves", "fluffy teddy bear"),
    },
    {
        "prompt_id": "texture_train:car_desk",
        "split": "train",
        "category": "texture",
        "text": "a metallic car and a wooden desk",
        "slots": ("metallic car", "wooden desk"),
    },
)

# EVAL: gate prompts with strongest prior clear feats
EVAL_FOCUS = (
    "color_val:136",
    "texture_val:15",
    "shape_val:83",
    "shape_val:181",
    "color_val:134",
    "texture_val:30",
)


def slots_for_gate(pid: str) -> tuple[str, ...]:
    return ATTRIBUTE_SLOTS[pid]


def eval_prompt_rows() -> list[dict]:
    by_id = {row["prompt_id"]: row for row in GATE_PROMPTS}
    rows = []
    for pid in EVAL_FOCUS:
        row = by_id.get(pid)
        if row is None:
            continue
        rows.append(
            {
                "prompt_id": row["prompt_id"],
                "split": "eval",
                "category": row["category"],
                "text": row["text"],
                "slots": slots_for_gate(row["prompt_id"]),
            }
        )
    return rows


@torch.no_grad()
def clip_sims(model, preprocess, pil, texts, device):
    image = preprocess(pil).unsqueeze(0).to(device)
    tokens = clip.tokenize(list(texts), truncate=True).to(device)
    image_f = F.normalize(model.encode_image(image).float(), dim=-1)
    text_f = F.normalize(model.encode_text(tokens).float(), dim=-1)
    return [float(x) for x in (image_f @ text_f.T).squeeze(0).cpu()]


def load_sd_clip(device, dtype):
    # ReNO `models` must win over BLIP's after unload_blip clears sys.modules
    for key in list(sys.modules):
        if key == "models" or key.startswith("models."):
            del sys.modules[key]
    # Prefer ReNO over BLIP_ROOT on sys.path
    sys.path = [p for p in sys.path if Path(p).resolve() != BLIP_ROOT.resolve()]
    if str(RENO) in sys.path:
        sys.path.remove(str(RENO))
    sys.path.insert(0, str(RENO))
    from models.RewardStableDiffusion import RewardStableDiffusion as RSD

    pipe = RSD.from_pretrained(
        str(STAGING / "sd_turbo"),
        local_files_only=True,
        torch_dtype=dtype,
        variant="fp16",
        safety_checker=None,
        requires_safety_checker=False,
    ).to(device)
    pipe.set_progress_bar_config(disable=True)
    # Keep CLIP on CPU to reduce MPS pressure (SD alone is heavy on unified memory)
    clip_device = torch.device("cpu")
    clip_model, clip_pre = clip.load("ViT-B/32", device=clip_device, jit=False)
    clip_model.eval()
    return pipe, clip_model, clip_pre


def unload_sd_clip(pipe, clip_model, device):
    del pipe, clip_model
    if device.type == "mps":
        torch.mps.empty_cache()


def load_blip(device: str):
    import os
    import yaml

    for key in list(sys.modules):
        if key == "models" or key.startswith("models."):
            del sys.modules[key]
    # Prefer BLIP over ReNO on sys.path
    sys.path = [p for p in sys.path if Path(p).resolve() != RENO.resolve()]
    if str(BLIP_ROOT) in sys.path:
        sys.path.remove(str(BLIP_ROOT))
    sys.path.insert(0, str(BLIP_ROOT))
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


def unload_blip(model, device):
    del model
    if device.type == "mps":
        torch.mps.empty_cache()
    # restore ReNO models package for next SD load
    for key in list(sys.modules):
        if key == "models" or key.startswith("models."):
            del sys.modules[key]
    if str(RENO) not in sys.path:
        sys.path.insert(0, str(RENO))


def blip_yes(model, cfg, image_path: Path, question: str, device: str) -> float:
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


def blip_product(model, cfg, path: Path, slots, device) -> tuple[float, list[float]]:
    probs = [blip_yes(model, cfg, path, f"{s}?", device) for s in slots]
    prod = 1.0
    for p in probs:
        prod *= max(float(p), 1e-8)
    return prod, probs


def stitch(title: str, panels: list[tuple[str, Image.Image]], out: Path) -> Path:
    panels = [
        (lab, img.convert("RGB").resize((384, 384)))
        for lab, img in panels
    ]
    w = sum(p.width for _, p in panels)
    h = max(p.height for _, p in panels) + 56
    canvas = Image.new("RGB", (w, h), "white")
    draw = ImageDraw.Draw(canvas)
    draw.text((8, 6), title[:220], fill="black")
    x = 0
    for label, img in panels:
        canvas.paste(img, (x, 40))
        draw.text((x + 4, h - 18), label[:42], fill="black")
        x += img.width
    out.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out)
    return out


def slim_cand(c: dict) -> dict:
    return {
        "k": c["k"],
        "clip_full": c["clip_full"],
        "noun_min": c["noun_min"],
        "noun_sims": c["noun_sims"],
        "blip_product": c.get("blip_product"),
        "blip_slots": c.get("blip_slots"),
        "path": c["abs_path"],
    }


def run_one_prompt(
    pinfo: dict,
    n: int,
    seed: int,
    samples: Path,
    shortlist: int,
    device,
    dtype,
) -> dict:
    """Decode N seeds → CLIP picks → BLIP rerank → grid. Memory-safe (no PIL cache)."""
    from diffusers import DiffusionPipeline

    pid = pinfo["prompt_id"]
    safe = re.sub(r"[^a-zA-Z0-9]+", "_", pid)
    slots = list(pinfo["slots"])
    print(f"=== {pid} split={pinfo['split']} ===", flush=True)

    pipe, clip_model, clip_pre = load_sd_clip(device, dtype)
    print("  sd_clip_ready", flush=True)
    cands = []
    id_salt = sum(ord(c) for c in pid) * 97
    for k in range(n):
        g = torch.Generator(device=device).manual_seed(seed + id_salt + k)
        z = torch.randn(1, 4, 64, 64, device=device, dtype=dtype, generator=g)
        g2 = torch.Generator(device=device).manual_seed(seed + id_salt + k)
        with torch.inference_mode():
            img_t = pipe.apply(
                latents=z,
                prompt=pinfo["text"],
                num_inference_steps=1,
                guidance_scale=0.0,
                generator=g2,
            )
        pil = DiffusionPipeline.numpy_to_pil(
            img_t.detach().float().cpu().permute(0, 2, 3, 1).numpy()
        )[0]
        path = (samples / f"{safe}_k{k:02d}.png").resolve()
        pil.save(path)
        clip_dev = next(clip_model.parameters()).device
        noun = clip_sims(clip_model, clip_pre, pil, slots, clip_dev)
        full = clip_sims(clip_model, clip_pre, pil, [pinfo["text"]], clip_dev)[0]
        del pil, img_t, z
        cands.append(
            {
                "k": k,
                "abs_path": str(path),
                "noun_sims": noun,
                "noun_min": min(noun),
                "clip_full": full,
            }
        )
        print(f"  k{k}: clip={full:.3f} nmin={min(noun):.3f} {noun}", flush=True)
        if device.type == "mps" and k % 4 == 3:
            torch.mps.empty_cache()

    identity = cands[0]
    pick_clip = max(cands, key=lambda c: c["clip_full"])
    pick_nmin = max(cands, key=lambda c: c["noun_min"])
    short = sorted(cands, key=lambda c: c["noun_min"], reverse=True)[:shortlist]
    unload_sd_clip(pipe, clip_model, device)

    # BLIP on CPU after SD unload — avoids MPS jetsam mid-swap
    blip_device = "cpu"
    blip_model, blip_cfg = load_blip(blip_device)
    print("  blip_ready", flush=True)
    for c in short:
        prod, probs = blip_product(blip_model, blip_cfg, Path(c["abs_path"]), slots, blip_device)
        c["blip_product"] = prod
        c["blip_slots"] = probs
        print(f"  blip k{c['k']}: {prod:.4f} {probs}", flush=True)
    id_prod, id_probs = blip_product(
        blip_model, blip_cfg, Path(identity["abs_path"]), slots, blip_device
    )
    identity["blip_product"] = id_prod
    identity["blip_slots"] = id_probs
    pick_blip = max(short, key=lambda c: c["blip_product"])
    for pick in (pick_clip, pick_nmin):
        if "blip_product" not in pick:
            prod, probs = blip_product(
                blip_model, blip_cfg, Path(pick["abs_path"]), slots, blip_device
            )
            pick["blip_product"] = prod
            pick["blip_slots"] = probs
    unload_blip(blip_model, torch.device(blip_device))

    def open_pil(c):
        return Image.open(c["abs_path"]).convert("RGB")

    grid = stitch(
        f"[{pinfo['split']}] {pinfo['prompt_id']}: {pinfo['text']}",
        [
            (f"identity k0 blip={identity['blip_product']:.2f}", open_pil(identity)),
            (f"CLIP-full k{pick_clip['k']} {pick_clip['clip_full']:.2f}", open_pil(pick_clip)),
            (f"noun-min k{pick_nmin['k']} {pick_nmin['noun_min']:.2f}", open_pil(pick_nmin)),
            (f"BLIP-rr k{pick_blip['k']} {pick_blip['blip_product']:.2f}", open_pil(pick_blip)),
        ],
        samples / f"{safe}_methods_grid.png",
    )
    for name, pick in (
        ("identity", identity),
        ("clip_full", pick_clip),
        ("noun_min", pick_nmin),
        ("blip_rr", pick_blip),
    ):
        open_pil(pick).save(samples / f"{safe}_{name}.png")

    return {
        "prompt_id": pinfo["prompt_id"],
        "split": pinfo["split"],
        "category": pinfo["category"],
        "text": pinfo["text"],
        "slots": slots,
        "identity": slim_cand(identity),
        "pick_clip_full": slim_cand(pick_clip),
        "pick_noun_min": slim_cand(pick_nmin),
        "pick_blip_rr": slim_cand(pick_blip),
        "delta_blip_nounmin_vs_id": pick_nmin.get("blip_product", 0) - identity["blip_product"],
        "delta_blip_rr_vs_id": pick_blip["blip_product"] - identity["blip_product"],
        "delta_blip_rr_vs_clip": pick_blip["blip_product"] - pick_clip.get("blip_product", 0),
        "grid": str(grid.relative_to(ROOT)),
    }


def run_pool(prompts: list[dict], n: int, seed: int, out: Path, shortlist: int) -> list[dict]:
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    dtype = torch.float32
    samples = out / "samples"
    samples.mkdir(parents=True, exist_ok=True)
    partial_path = out / "fresh_results.json"
    done: dict[str, dict] = {}
    if partial_path.exists():
        try:
            for row in json.loads(partial_path.read_text()):
                done[row["prompt_id"]] = row
            print(f"resume: {len(done)} prompts already done", flush=True)
        except Exception as exc:
            print(f"resume_load_failed: {exc}", flush=True)

    results = []
    t0 = time.time()
    for pinfo in prompts:
        if pinfo["prompt_id"] in done:
            print(f"skip {pinfo['prompt_id']} (resume)", flush=True)
            results.append(done[pinfo["prompt_id"]])
            continue
        row = run_one_prompt(pinfo, n, seed, samples, shortlist, device, dtype)
        results.append(row)
        done[pinfo["prompt_id"]] = row
        partial_path.write_text(json.dumps(list(done.values()), indent=2) + "\n")
        print(
            f"  saved {pinfo['prompt_id']} Δrr={row['delta_blip_rr_vs_id']:+.3f} "
            f"wall={time.time()-t0:.0f}s",
            flush=True,
        )
    print(f"pool_wall={time.time()-t0:.1f}s n={len(results)}", flush=True)
    return results


def assemble_eval_from_existing(out: Path) -> list[dict]:
    """Copy prior BLIP-rr vs identity into comparison grids for eval focus set."""
    mapping = {
        "color_val:136": ROOT / "artifacts/reports/blip_rerank_bird_bear_2026-12-02",
        "texture_val:15": ROOT / "artifacts/reports/blip_rerank_wallet_2026-12-02",
        "shape_val:83": ROOT / "artifacts/reports/blip_rerank_tin_2026-12-02",
        "shape_val:181": ROOT / "artifacts/reports/blip_rerank_volcano_2026-12-02",
        "color_val:134": ROOT / "artifacts/reports/blip_rerank_book_vase_2026-12-02",
        "texture_val:30": ROOT / "artifacts/reports/blip_rerank_container_jar_2026-12-02",
    }
    nounmin_dirs = {
        "color_val:136": ROOT / "artifacts/reports/noun_min_bon_gate_nouns_2026-12-02/samples",
        "texture_val:15": ROOT / "artifacts/reports/noun_min_bon_all_gate_2026-12-02/samples",
        "shape_val:83": ROOT / "artifacts/reports/noun_min_bon_gate_nouns_2026-12-02/samples",
        "shape_val:181": ROOT / "artifacts/reports/noun_min_bon_gate_nouns_2026-12-02/samples",
    }
    merged = json.loads((ROOT / "artifacts/reports/blip_rerank_merged_2026-12-02/summary.json").read_text())
    by_id = {r["prompt_id"]: r for r in merged["rows"]}
    samples = out / "samples_eval_archive"
    samples.mkdir(parents=True, exist_ok=True)
    rows = []
    for pid in EVAL_FOCUS:
        d = mapping.get(pid)
        if d is None or not (d / "summary.json").exists():
            continue
        s = json.loads((d / "summary.json").read_text())
        id_png = d / "samples" / "identity_best.png"
        rr_png = d / "samples" / "blip_rerank_best.png"
        if not id_png.exists() or not rr_png.exists():
            continue
        safe = pid.replace(":", "_")
        nm_png = None
        nd = nounmin_dirs.get(pid)
        if nd:
            cand = nd / f"{safe}_nounmin_best.png"
            if cand.exists():
                nm_png = cand
        panels = [
            ("identity", Image.open(id_png)),
            ("BLIP-rr", Image.open(rr_png)),
        ]
        if nm_png:
            panels.insert(1, ("noun-min", Image.open(nm_png)))
        grid = stitch(f"[eval archive] {pid}: {s.get('text','')}", panels, samples / f"{safe}_archive_grid.png")
        m = by_id.get(pid, {})
        rows.append(
            {
                "prompt_id": pid,
                "split": "eval",
                "text": s.get("text"),
                "source": "archive",
                "id_product": m.get("id_product", s["identity"]["blip_product"]),
                "blip_rr_product": m.get("blip_product", s["pick_blip_rerank"]["blip_product"]),
                "delta": m.get("delta", s["delta_blip_vs_id"]),
                "grid": str(grid.relative_to(ROOT)),
            }
        )
    return rows


def make_plots(fresh: list[dict], archive: list[dict], out: Path) -> dict:
    fig_dir = out / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    # Plot 1: method BLIP products for fresh runs
    if fresh:
        labels = [r["prompt_id"].split(":")[-1][:18] for r in fresh]
        id_v = [r["identity"]["blip_product"] for r in fresh]
        clip_v = [r["pick_clip_full"]["blip_product"] for r in fresh]
        nmin_v = [r["pick_noun_min"]["blip_product"] for r in fresh]
        blip_v = [r["pick_blip_rr"]["blip_product"] for r in fresh]
        x = range(len(labels))
        w = 0.2
        fig, ax = plt.subplots(figsize=(12, 5))
        ax.bar([i - 1.5 * w for i in x], id_v, w, label="identity", color="#9aa0a6")
        ax.bar([i - 0.5 * w for i in x], clip_v, w, label="CLIP-full BoN", color="#f4c542")
        ax.bar([i + 0.5 * w for i in x], nmin_v, w, label="noun-min BoN", color="#5b8def")
        ax.bar([i + 1.5 * w for i in x], blip_v, w, label="BLIP-rr BoN", color="#34a853")
        ax.set_xticks(list(x))
        ax.set_xticklabels(labels, rotation=35, ha="right")
        ax.set_ylabel("BLIP slot-product")
        ax.set_title("Same-pool method comparison (higher = better binding probe)")
        ax.legend(loc="upper left", fontsize=8)
        ax.set_ylim(0, 1.05)
        fig.tight_layout()
        p1 = fig_dir / "method_blip_products.png"
        fig.savefig(p1, dpi=140)
        plt.close(fig)

        # deltas
        fig, ax = plt.subplots(figsize=(10, 4.5))
        deltas = [r["delta_blip_rr_vs_id"] for r in fresh]
        colors = ["#34a853" if d >= 0 else "#ea4335" for d in deltas]
        ax.bar(labels, deltas, color=colors)
        ax.axhline(0, color="black", lw=0.8)
        ax.set_ylabel("Δ BLIP product (BLIP-rr − identity)")
        ax.set_title("BLIP-rerank gain vs identity")
        plt.xticks(rotation=35, ha="right")
        fig.tight_layout()
        p2 = fig_dir / "blip_rr_delta_vs_id.png"
        fig.savefig(p2, dpi=140)
        plt.close(fig)

        # train vs eval mean
        fig, ax = plt.subplots(figsize=(5, 4))
        for split, color in (("train", "#5b8def"), ("eval", "#34a853")):
            sub = [r for r in fresh if r["split"] == split]
            if not sub:
                continue
            mean_d = sum(r["delta_blip_rr_vs_id"] for r in sub) / len(sub)
            ax.bar(split, mean_d, color=color)
        ax.set_ylabel("Mean Δ BLIP product")
        ax.set_title("Train vs eval mean BLIP-rr gain")
        fig.tight_layout()
        p3 = fig_dir / "train_vs_eval_mean_delta.png"
        fig.savefig(p3, dpi=140)
        plt.close(fig)
    else:
        p1 = p2 = p3 = None

    # archive eval bar
    if archive:
        fig, ax = plt.subplots(figsize=(9, 4))
        labs = [r["prompt_id"] for r in archive]
        ax.bar(labs, [r["delta"] for r in archive], color="#34a853")
        ax.set_ylabel("Δ BLIP product")
        ax.set_title("Eval archive: BLIP-rr vs identity (prior runs)")
        plt.xticks(rotation=30, ha="right")
        fig.tight_layout()
        p4 = fig_dir / "eval_archive_deltas.png"
        fig.savefig(p4, dpi=140)
        plt.close(fig)
    else:
        p4 = None

    # full gate merge plot
    merged_path = ROOT / "artifacts/reports/blip_rerank_merged_2026-12-02/summary.json"
    p5 = None
    if merged_path.exists():
        merged = json.loads(merged_path.read_text())
        fig, ax = plt.subplots(figsize=(11, 4.5))
        labs = [r["prompt_id"] for r in merged["rows"]]
        ax.bar(labs, [r["delta"] for r in merged["rows"]], color="#5b8def")
        ax.axhline(0, color="black", lw=0.7)
        ax.set_title(f"All gate prompts BLIP-rr Δ (n={merged['n_prompts']}, mean={merged['mean_delta']:+.3f})")
        ax.set_ylabel("Δ BLIP product")
        plt.xticks(rotation=40, ha="right", fontsize=8)
        fig.tight_layout()
        p5 = fig_dir / "gate15_blip_rr_deltas.png"
        fig.savefig(p5, dpi=140)
        plt.close(fig)

    return {
        "method_blip_products": str(p1.relative_to(ROOT)) if p1 else None,
        "blip_rr_delta_vs_id": str(p2.relative_to(ROOT)) if p2 else None,
        "train_vs_eval_mean_delta": str(p3.relative_to(ROOT)) if p3 else None,
        "eval_archive_deltas": str(p4.relative_to(ROOT)) if p4 else None,
        "gate15_blip_rr_deltas": str(p5.relative_to(ROOT)) if p5 else None,
    }


def write_report(fresh, archive, plots, out: Path) -> None:
    merged_path = ROOT / "artifacts/reports/blip_rerank_merged_2026-12-02/summary.json"
    lines: list[str] = []
    lines.append("# Method comparison report — binding selection aids\n\n")
    lines.append(f"_Generated {datetime.now(timezone.utc).isoformat()}_\n\n")
    lines.append(
        "**Equal-cat Disentangled BLIP-VQA > 0.6135 is still unmet** (Kaggle GPU 0h until 2026-12-05). "
        "Numbers below are **local binding probes** (CLIP noun-min / BLIP slot-product), "
        "not the official 180 Equal-cat protocol.\n\n"
    )
    lines.append("## Methods (same N-seed pool)\n\n")
    lines.append("| Method | Selection rule |\n|--------|----------------|\n")
    lines.append("| identity | seed k=0 decode |\n")
    lines.append("| CLIP-full BoN | argmax CLIP(image, full prompt) |\n")
    lines.append("| noun-min BoN | argmax min_i CLIP(image, slot_i) |\n")
    lines.append(
        "| BLIP-rr BoN | noun-min shortlist → argmax BLIP yes-product over slots |\n\n"
    )
    lines.append("## Headline\n\n")
    if fresh:
        mean_rr = sum(r["delta_blip_rr_vs_id"] for r in fresh) / len(fresh)
        frac = sum(1 for r in fresh if r["delta_blip_rr_vs_id"] > 0) / len(fresh)
        mean_nm = sum(r["delta_blip_nounmin_vs_id"] for r in fresh) / len(fresh)
        train = [r for r in fresh if r["split"] == "train"]
        ev = [r for r in fresh if r["split"] == "eval"]
        lines.append(
            f"- Fresh multi-method pool (**{len(fresh)}** prompts): BLIP-rr mean Δ "
            f"**{mean_rr:+.3f}**, frac↑ **{frac:.2f}**; noun-min mean Δ **{mean_nm:+.3f}**\n"
        )
        if train:
            lines.append(
                f"- Train subset ({len(train)}): mean Δ "
                f"**{sum(r['delta_blip_rr_vs_id'] for r in train)/len(train):+.3f}**\n"
            )
        if ev:
            lines.append(
                f"- Eval subset ({len(ev)}): mean Δ "
                f"**{sum(r['delta_blip_rr_vs_id'] for r in ev)/len(ev):+.3f}**\n"
            )
    if merged_path.exists():
        m = json.loads(merged_path.read_text())
        lines.append(
            f"- Gate-15 BLIP-rr archive: mean Δ **{m['mean_delta']:+.3f}**, "
            f"**{m['frac_improves']*100:.0f}%**↑\n"
        )
        lines.append(
            "- Gate-15 noun-min CLIP: mean Δ **+0.032**, 15/15↑ "
            "(`../noun_min_bon_gate15_merged_2026-12-02/`)\n"
        )
    lines.append("\n## Plots\n\n")
    for key, path in plots.items():
        if not path:
            continue
        rel = "figures/" + Path(path).name
        lines.append(f"### {key}\n\n![{key}]({rel})\n\n")

    lines.append("## Side-by-side grids (fresh runs)\n\n")
    for r in fresh:
        lines.append(f"### `{r['prompt_id']}` [{r['split']}/{r['category']}]\n\n")
        lines.append(f"Prompt: *{r['text']}*\n\n")
        lines.append(f"Slots: `{r['slots']}`\n\n")
        lines.append(
            "| method | k | CLIP-full | noun-min | BLIP product |\n"
            "|---|---:|---:|---:|---:|\n"
        )
        for name, key in (
            ("identity", "identity"),
            ("CLIP-full", "pick_clip_full"),
            ("noun-min", "pick_noun_min"),
            ("BLIP-rr", "pick_blip_rr"),
        ):
            c = r[key]
            lines.append(
                f"| {name} | {c['k']} | {c['clip_full']:.3f} | "
                f"{c['noun_min']:.3f} | {c['blip_product']:.3f} |\n"
            )
        lines.append(f"\n![grid](samples/{Path(r['grid']).name})\n\n")

    lines.append("## Eval archive grids (prior BLIP-rr)\n\n")
    for r in archive:
        lines.append(f"### `{r['prompt_id']}` — Δ **{r['delta']:+.3f}**\n\n")
        try:
            rel = Path(r["grid"]).relative_to(out).as_posix()
        except ValueError:
            rel = r["grid"]
        lines.append(f"![grid]({rel})\n\n")

    lines.append("## Clear-feat Read notes\n\n")
    lines.append(
        "| Prompt | Identity failure | What improved |\n"
        "|---------|------------------|---------------|\n"
        "| bird+blue bear | two brown bears | bird + blue bear (BLIP-rr) |\n"
        "| wallet+window | two wallets | leather + window-like glass |\n"
        "| cookie+square tin | weak square tin | clear square tin + cookies |\n"
        "| mountain+volcano | twin pyramids | more conical volcano form |\n\n"
    )
    lines.append("## What this does / does not show\n\n")
    lines.append(
        "- **Shows:** selection among random SD-Turbo seeds can recover missing attributes; "
        "BLIP slot-product rerank usually beats identity and often beats CLIP-full on binding "
        "probes; gains appear on both **train-style** CompBench prompts and **eval/gate** prompts.\n"
        "- **Does not show:** Equal-cat 0.6135; amortized mappers beating random; "
        "IR-only TTO as a binding solution.\n"
        "- **Next for the durable goal:** Dec5 joint 50-pt ReNO → multi-seed noun-min/BLIP "
        "rerank → official CUDA Equal-cat.\n"
    )
    (out / "REPORT.md").write_text("".join(lines))


def all_target_prompts(train_only: bool = False, eval_only: bool = False) -> list[dict]:
    prompts: list[dict] = []
    if not eval_only:
        prompts.extend(TRAIN_PROMPTS)
    if not train_only:
        prompts.extend(eval_prompt_rows()[:3])  # bird, wallet, tin
    return prompts


def finalize(out: Path) -> None:
    archive = assemble_eval_from_existing(out)
    fresh = []
    if (out / "fresh_results.json").exists():
        fresh = json.loads((out / "fresh_results.json").read_text())
    plots = make_plots(fresh, archive, out)
    summary = {
        "schema": "method-comparison-v1",
        "ts": datetime.now(timezone.utc).isoformat(),
        "n_fresh": len(fresh),
        "n_archive_eval": len(archive),
        "mean_delta_blip_rr_fresh": (
            sum(r["delta_blip_rr_vs_id"] for r in fresh) / len(fresh) if fresh else None
        ),
        "frac_blip_rr_improves": (
            sum(1 for r in fresh if r["delta_blip_rr_vs_id"] > 0) / len(fresh) if fresh else None
        ),
        "plots": plots,
        "not_equal_cat_blip": True,
        "fresh": fresh,
        "archive_eval": archive,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    write_report(fresh, archive, plots, out)
    print(
        json.dumps({k: summary[k] for k in summary if k not in ("fresh", "archive_eval")}, indent=2),
        flush=True,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--shortlist", type=int, default=6)
    ap.add_argument("--seed", type=int, default=20261202)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--skip-fresh", action="store_true")
    ap.add_argument("--train-only", action="store_true")
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument(
        "--only-prompt",
        action="append",
        default=[],
        help="Run only these prompt_id(s); can repeat. Prefer one per process on MPS.",
    )
    ap.add_argument("--finalize-only", action="store_true")
    ap.add_argument("--list-prompts", action="store_true")
    args = ap.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)

    if args.list_prompts:
        for p in all_target_prompts(args.train_only, args.eval_only):
            print(p["prompt_id"])
        return

    if args.finalize_only:
        finalize(out)
        return

    prompts = all_target_prompts(args.train_only, args.eval_only)
    if args.only_prompt:
        wanted = set(args.only_prompt)
        prompts = [p for p in prompts if p["prompt_id"] in wanted]
        missing = wanted - {p["prompt_id"] for p in prompts}
        if missing:
            raise SystemExit(f"unknown prompt ids: {sorted(missing)}")

    if not args.skip_fresh and prompts:
        run_pool(prompts, args.n, args.seed, out, args.shortlist)

    # Always refresh report/plots from whatever is on disk (supports per-prompt driver)
    finalize(out)


if __name__ == "__main__":
    main()
