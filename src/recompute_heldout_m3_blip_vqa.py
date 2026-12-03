#!/usr/bin/env python3
"""Equal-cat Disentangled BLIP-VQA for regenerated held-out M3 images only."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from recompute_heldout_blip_vqa_local import (  # noqa: E402
    BERT,
    CKPT,
    PUBLISHED,
    SOURCE,
    _patch_evaluator,
    _pick_device,
)
from t2i_blip_vqa_adapter import ImageEntry, prepare_run, read_run, verify_source  # noqa: E402

DEFAULT_M3 = ROOT / "artifacts/heldout_m3_regen_20261203T133158Z"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--m3-root", type=Path, default=DEFAULT_M3)
    ap.add_argument("--categories", nargs="+", default=["color", "shape", "texture"])
    ap.add_argument("--device", default=None)
    ap.add_argument("--np-num", type=int, default=8)
    ap.add_argument("--limit-per-run", type=int, default=0)
    args = ap.parse_args()

    m3_root = args.m3_root.resolve()
    gen_path = m3_root / "generation_m3.json"
    gen = json.loads(gen_path.read_text())
    records = [r for r in gen["records"] if r["method"] == "m3" and r["category"] in args.categories]
    if not records:
        raise SystemExit("no m3 records")

    device = _pick_device(args.device)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = ROOT / f"artifacts/heldout_m3_vqa_{stamp}"
    out.mkdir(parents=True, exist_ok=False)
    print(f"device={device} out={out} n={len(records)}", flush=True)

    verify_source(SOURCE)
    eval_root = Path(tempfile.mkdtemp(prefix="riml_blip_m3_"))
    eval_work = eval_root / "BLIPvqa_eval"
    shutil.copytree(SOURCE / "BLIPvqa_eval", eval_work, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    _patch_evaluator(eval_work, device, CKPT.resolve(), BERT.resolve())

    groups: dict[tuple[str, str], list[ImageEntry]] = {}
    for row in records:
        local = m3_root / row["image_path"]
        if not local.is_file():
            # generation paths are relative; also try heldout-images/<pair>/m3.png
            pair = Path(row["image_path"]).parent.name
            local = m3_root / "heldout-images" / pair / "m3.png"
        if not local.is_file():
            raise FileNotFoundError(local)
        entry = ImageEntry(
            row["prompt_id"],
            row["prompt"],
            str(row["seed"]),
            hashlib.sha256(f"{row['prompt_id']}\0{row['seed']}\0m3".encode()).hexdigest(),
            str(local.resolve()),
            "m3",
            row["category"],
            row["group_id"],
        )
        groups.setdefault((row["category"], "m3"), []).append(entry)

    vqa_root = out / "vqa"
    vqa_root.mkdir()
    audited = {}
    env = dict(
        os.environ,
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        USE_TF="0",
        USE_FLAX="0",
        TORCH_FORCE_WEIGHTS_ONLY_LOAD="1",
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONUNBUFFERED="1",
    )
    env.pop("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", None)

    for (category, method), entries in sorted(groups.items()):
        entries = sorted(entries, key=lambda e: (e.prompt_id, e.seed))
        if args.limit_per_run > 0:
            entries = entries[: args.limit_per_run]
        run_dir = vqa_root / f"{category}-{method}"
        print(f"prepare {run_dir.name} n={len(entries)}", flush=True)
        prepare_run(entries, run_dir, SOURCE)
        log_path = out / f"vqa-{run_dir.name}.log"
        t0 = time.monotonic()
        with log_path.open("w") as log:
            rc = subprocess.run(
                [sys.executable, "BLIP_vqa.py", "--out_dir", str(run_dir), "--np_num", str(args.np_num)],
                cwd=str(eval_work),
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
            ).returncode
        if rc != 0:
            raise RuntimeError(f"BLIP_vqa failed {run_dir.name}; see {log_path}")
        result = read_run(run_dir, np_num=args.np_num)
        (run_dir / "audited_results.json").write_text(json.dumps(result, indent=2) + "\n")
        audited[run_dir.name] = {
            "official_mean": result["official_mean"],
            "n_rows": len(result["rows"]),
            "seconds": time.monotonic() - t0,
        }
        print(json.dumps({"done": run_dir.name, **audited[run_dir.name]}), flush=True)

    table = {}
    for name, stats in audited.items():
        cat, meth = name.split("-", 1)
        table.setdefault(cat, {})[meth] = stats["official_mean"]

    equal_cat = None
    if set(args.categories) >= {"color", "shape", "texture"} and all("m3" in table.get(c, {}) for c in ("color", "shape", "texture")):
        equal_cat = sum(table[c]["m3"] for c in ("color", "shape", "texture")) / 3.0

    published = json.loads(PUBLISHED.read_text()) if PUBLISHED.is_file() else {}
    prior = {
        "random": 0.613508888888889,
        "teacher": 0.7427127777777778,
        "m1": 0.5890016666666666,
        "m2": 0.5881466666666667,
    }
    # prefer verified local recompute if present
    ver = ROOT / "artifacts/heldout_vqa_recompute_20261203T002201Z/VERIFIED.json"
    if ver.is_file():
        prior.update(json.loads(ver.read_text()).get("equal_cat") or {})

    summary = {
        "schema": "heldout-m3-vqa-v1",
        "ts": datetime.now(timezone.utc).isoformat(),
        "device": device,
        "m3_root": str(m3_root),
        "checkpoint_sha256": gen.get("checkpoint_sha256"),
        "np_num": args.np_num,
        "limit_per_run": args.limit_per_run,
        "audited": audited,
        "by_category_method": table,
        "equal_cat_m3": equal_cat,
        "equal_cat_context": prior,
        "old_m3_note": "Previous published M3 had no images; val MSE 1587.7.",
        "limitations": [
            "Compatibility-adapted BLIP-VQA on local device.",
            "M3 images decoded with diffusers AutoPipeline (not RewardStableDiffusion.apply).",
            "Primary M3 sample_steps=4.",
        ],
    }
    (out / "vqa_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)
    shutil.rmtree(eval_root, ignore_errors=True)


if __name__ == "__main__":
    main()
