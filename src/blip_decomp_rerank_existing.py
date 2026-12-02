#!/usr/bin/env python3
"""Re-rank existing BoN PNGs with attribute-decomposed BLIP questions.

Uses already-decoded samples/k*.png (no SD regen). Not Equal-cat.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from blip_attr_decompose_probe import blip_yes, load_blip  # noqa: E402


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


def product(vals: list[float]) -> float:
    p = 1.0
    for v in vals:
        p *= max(float(v), 1e-8)
    return p


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", type=Path, required=True, help="Dir with k*.png")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--prompt-id", default="")
    ap.add_argument("--text", default="")
    ap.add_argument(
        "--questions",
        nargs="+",
        required=True,
        help="BLIP yes/no questions; score = product of answers",
    )
    ap.add_argument("--shortlist", type=int, default=0, help="If >0, only score first N by filename order after identity")
    ap.add_argument("--also-score", type=Path, nargs="*", default=[], help="Extra named PNGs e.g. identity_best blip_rerank_best")
    ap.add_argument(
        "--max-new",
        type=int,
        default=0,
        help="Score at most N new k*.png then exit (0=all). Avoids macOS jetsam on long BLIP sessions.",
    )
    args = ap.parse_args()

    samples = args.samples.resolve()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    (out / "samples").mkdir(exist_ok=True)

    ks = sorted(samples.glob("k*.png"))
    if not ks:
        raise SystemExit(f"no k*.png in {samples}")
    if args.shortlist > 0:
        # keep identity k00 + top shortlist by lexical then all if few
        ks = ks[: max(args.shortlist, 1)]

    partial_path = out / "partial_rows.json"
    rows = []
    done_names: set[str] = set()
    if partial_path.exists():
        try:
            rows = json.loads(partial_path.read_text())
            done_names = {r["name"] for r in rows}
            print(f"resume_partial n={len(rows)}", flush=True)
        except Exception:
            rows, done_names = [], set()

    pending = [p for p in ks if p.name not in done_names]
    if args.max_new > 0:
        pending = pending[: args.max_new]

    device = "cpu"
    model, cfg = load_blip(device) if pending else (None, None)

    for path in pending:
        probs = {
            q: blip_yes(model, cfg, path, q if q.endswith("?") else q + "?", device)
            for q in args.questions
        }
        vals = list(probs.values())
        try:
            rel = str(path.relative_to(ROOT))
        except ValueError:
            rel = str(path)
        row = {
            "path": rel,
            "abs_path": str(path),
            "name": path.name,
            "probs": probs,
            "decomp_product": product(vals),
            "decomp_min": min(vals),
        }
        rows.append(row)
        done_names.add(path.name)
        partial_path.write_text(json.dumps(rows, indent=2) + "\n")
        print(f"{path.name}: prod={row['decomp_product']:.4f} min={row['decomp_min']:.4f} {probs}", flush=True)

    remaining = [p for p in ks if p.name not in done_names]
    if remaining:
        print(f"chunk_exit scored={len(rows)} remaining={len(remaining)}", flush=True)
        return

    if model is None:
        model, cfg = load_blip(device)

    # also score named refs
    named = {}
    for p in args.also_score:
        p = p.resolve()
        if not p.exists():
            continue
        probs = {q: blip_yes(model, cfg, p, q if q.endswith("?") else q + "?", device) for q in args.questions}
        vals = list(probs.values())
        named[p.name] = {
            "path": str(p),
            "probs": probs,
            "decomp_product": product(vals),
            "decomp_min": min(vals),
        }

    identity = next((r for r in rows if r["name"] == "k00.png"), rows[0])
    pick = max(rows, key=lambda r: r["decomp_product"])

    id_img = Image.open(identity["abs_path"]).convert("RGB")
    pick_img = Image.open(pick["abs_path"]).convert("RGB")
    # prior blip_rr if present
    prior = samples / "blip_rerank_best.png"
    panels = [
        (f"id {identity['name']} p={identity['decomp_product']:.2f}", id_img),
        (f"decomp-pick {pick['name']} p={pick['decomp_product']:.2f}", pick_img),
    ]
    if prior.exists():
        prior_probs = {q: blip_yes(model, cfg, prior, q if q.endswith("?") else q + "?", device) for q in args.questions}
        prior_prod = product(list(prior_probs.values()))
        panels.insert(1, (f"compound-BLIP-rr p={prior_prod:.2f}", Image.open(prior).convert("RGB")))
        named["blip_rerank_best.png"] = {
            "path": str(prior),
            "probs": prior_probs,
            "decomp_product": prior_prod,
            "decomp_min": min(prior_probs.values()),
        }

    grid = stitch(f"{args.prompt_id}: decomp-rerank {args.questions}", panels)
    grid_path = out / "samples" / "compare_grid.png"
    grid.save(grid_path)
    pick_img.save(out / "samples" / "decomp_pick_best.png")
    id_img.save(out / "samples" / "identity_best.png")

    summary = {
        "schema": "blip-decomp-rerank-existing-v1",
        "ts": datetime.now(timezone.utc).isoformat(),
        "prompt_id": args.prompt_id,
        "text": args.text,
        "questions": args.questions,
        "samples_dir": str(samples),
        "n_scored": len(rows),
        "identity": {k: identity[k] for k in ("name", "probs", "decomp_product", "decomp_min", "path")},
        "pick_decomp": {k: pick[k] for k in ("name", "probs", "decomp_product", "decomp_min", "path")},
        "delta_decomp_product": pick["decomp_product"] - identity["decomp_product"],
        "named": named,
        "not_equal_cat_blip": True,
        "grid": str(grid_path.relative_to(ROOT)) if grid_path.is_relative_to(ROOT) else str(grid_path),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({k: summary[k] for k in summary if k not in ("named",)}, indent=2), flush=True)


if __name__ == "__main__":
    main()
