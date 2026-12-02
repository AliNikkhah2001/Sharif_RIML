"""Build a quality-checked gallery from local teacher pair images.

Selects >=100 samples stratified by category using teacher reward traces,
writes contact sheets, per-sample JSON, and a summary for report fill-in.
Does not invent metrics: scores come from stored teacher traces.
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


def _category(prompt_id: str) -> str:
    if prompt_id.startswith("color"):
        return "color"
    if prompt_id.startswith("shape"):
        return "shape"
    if prompt_id.startswith("texture"):
        return "texture"
    return "other"


def _best_loss(teacher: dict) -> float:
    idx = teacher.get("best_index")
    trace = teacher.get("trace") or []
    if isinstance(idx, int) and 0 <= idx < len(trace):
        return float(trace[idx]["weighted_reward_loss"])
    return float(min(t["weighted_reward_loss"] for t in trace))


def load_pairs(root: Path) -> list[dict]:
    rows = []
    for rec_path in sorted(root.glob("*/record.json")):
        payload = json.loads(rec_path.read_text(encoding="utf-8"))["payload"]
        record = payload["record"]
        teacher = payload["teacher"]
        image = rec_path.parent / "image.png"
        if not image.is_file():
            continue
        with Image.open(image) as im:
            w, h = im.size
            mode = im.mode
        loss = _best_loss(teacher)
        best = teacher["trace"][teacher["best_index"]]["losses"]
        rows.append({
            "pair_id": rec_path.parent.name,
            "path": str(image),
            "prompt": record["prompt"],
            "prompt_id": record["prompt_id"],
            "seed": record["seed"],
            "split": record["split"],
            "category": _category(record["prompt_id"]),
            "best_index": teacher["best_index"],
            "weighted_reward_loss": loss,
            "losses": {k: float(v) for k, v in best.items()},
            "image_width": w,
            "image_height": h,
            "image_mode": mode,
            "checks": {
                "exists": True,
                "finite_size": w >= 256 and h >= 256,
                "rgb_compatible": mode in {"RGB", "RGBA"},
                "prompt_pair_form": (" and a " in record["prompt"].lower()
                                     or " and an " in record["prompt"].lower()),
            },
        })
    return rows


def select_stratified(rows: list[dict], n: int = 100) -> list[dict]:
    # Prefer lower weighted_reward_loss (teacher objective).
    eligible = [r for r in rows if all(r["checks"].values())]
    eligible.sort(key=lambda r: (r["weighted_reward_loss"], r["pair_id"]))
    by_cat: dict[str, list[dict]] = {}
    for r in eligible:
        by_cat.setdefault(r["category"], []).append(r)
    cats = [c for c in ("color", "shape", "texture") if c in by_cat]
    if not cats:
        return eligible[:n]
    per = n // len(cats)
    rem = n - per * len(cats)
    chosen = []
    for i, c in enumerate(cats):
        take = per + (1 if i < rem else 0)
        chosen.extend(by_cat[c][:take])
    # fill if a category was short
    if len(chosen) < n:
        have = {r["pair_id"] for r in chosen}
        for r in eligible:
            if r["pair_id"] in have:
                continue
            chosen.append(r)
            if len(chosen) >= n:
                break
    return chosen[:n]


def contact_sheet(paths: list[Path], out: Path, cols: int = 10, thumb: int = 128) -> None:
    if not paths:
        return
    rows = math.ceil(len(paths) / cols)
    sheet = Image.new("RGB", (cols * thumb, rows * thumb), (245, 245, 245))
    for i, path in enumerate(paths):
        with Image.open(path) as im:
            im = im.convert("RGB")
            im.thumbnail((thumb, thumb))
            x = (i % cols) * thumb
            y = (i // cols) * thumb
            sheet.paste(im, (x, y))
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out)


def annotated_strip(samples: list[dict], out: Path, limit: int = 12) -> None:
    """Wide strip with prompt text for manual visual review."""
    thumbs = []
    for s in samples[:limit]:
        with Image.open(s["path"]) as im:
            im = im.convert("RGB")
            im.thumbnail((256, 256))
            canvas = Image.new("RGB", (256, 320), (255, 255, 255))
            canvas.paste(im, (0, 0))
            draw = ImageDraw.Draw(canvas)
            text = f"{s['category']}|loss={s['weighted_reward_loss']:.2f}\n{s['prompt'][:70]}"
            draw.multiline_text((4, 258), text, fill=(20, 20, 20))
            thumbs.append(canvas)
    if not thumbs:
        return
    w = sum(t.size[0] for t in thumbs)
    h = max(t.size[1] for t in thumbs)
    strip = Image.new("RGB", (w, h), (255, 255, 255))
    x = 0
    for t in thumbs:
        strip.paste(t, (x, 0))
        x += t.size[0]
    out.parent.mkdir(parents=True, exist_ok=True)
    strip.save(out)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs-root", type=Path,
                        default=Path("artifacts/teacher_test_180_v1/pairs"))
    parser.add_argument("--out-dir", type=Path,
                        default=Path("artifacts/qa_gallery_v1"))
    parser.add_argument("--n", type=int, default=100)
    args = parser.parse_args(argv)

    rows = load_pairs(args.pairs_root)
    selected = select_stratified(rows, args.n)
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    gallery = out / "selected"
    if gallery.exists():
        shutil.rmtree(gallery)
    gallery.mkdir(parents=True)

    exported = []
    for i, row in enumerate(selected, 1):
        dest = gallery / f"{i:03d}_{row['category']}_{row['pair_id'][:10]}.png"
        shutil.copy2(row["path"], dest)
        meta = dict(row)
        meta["gallery_index"] = i
        meta["gallery_path"] = str(dest)
        (gallery / f"{i:03d}_{row['category']}_{row['pair_id'][:10]}.json").write_text(
            json.dumps(meta, indent=2) + "\n", encoding="utf-8"
        )
        exported.append(meta)

    contact_sheet([Path(r["gallery_path"]) for r in exported], out / "contact_sheet_100.png", cols=10)
    annotated_strip(exported, out / "review_strip_top12.png", limit=12)

    # plots: loss histogram via simple PNG bars (no matplotlib dependency risk)
    losses = [r["weighted_reward_loss"] for r in rows]
    sel_losses = [r["weighted_reward_loss"] for r in exported]
    summary = {
        "schema": "teacher-qa-gallery-v1",
        "source_pairs_root": str(args.pairs_root),
        "n_available": len(rows),
        "n_selected": len(exported),
        "selection_rule": "stratified by category; lowest weighted_reward_loss; hard checks on image/prompt",
        "checks_required": ["exists", "finite_size", "rgb_compatible", "prompt_pair_form"],
        "loss_stats_all": {
            "min": min(losses) if losses else None,
            "max": max(losses) if losses else None,
            "mean": sum(losses) / len(losses) if losses else None,
        },
        "loss_stats_selected": {
            "min": min(sel_losses) if sel_losses else None,
            "max": max(sel_losses) if sel_losses else None,
            "mean": sum(sel_losses) / len(sel_losses) if sel_losses else None,
        },
        "counts_by_category": {
            c: sum(1 for r in exported if r["category"] == c)
            for c in ("color", "shape", "texture", "other")
        },
        "selected": exported,
        "artifacts": {
            "contact_sheet": str(out / "contact_sheet_100.png"),
            "review_strip": str(out / "review_strip_top12.png"),
            "gallery_dir": str(gallery),
        },
        "limitations": [
            "Quality ranking uses stored teacher reward losses, not a new human study.",
            "Visual pass still required; automated checks only gate resolution/format/prompt form.",
            "These are teacher outputs, not mapper outputs; mapper remains unpromoted until val MSE << 0.03.",
        ],
    }
    (out / "qa_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "n_available": summary["n_available"],
        "n_selected": summary["n_selected"],
        "counts_by_category": summary["counts_by_category"],
        "loss_stats_selected": summary["loss_stats_selected"],
        "contact_sheet": summary["artifacts"]["contact_sheet"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
