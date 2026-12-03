#!/usr/bin/env python3
"""Re-score frozen held-out images with pinned CompBench BLIP-VQA (local CPU/MPS/CUDA).

Uses artifacts/heldout_complete_v9/{heldout-images.zip,generation.json}.
Patches hardcoded CUDA in a private evaluator copy. Writes a new summary under
artifacts/heldout_vqa_recompute_<stamp>/ — does not silently overwrite v9 primary.
"""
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
import zipfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from t2i_blip_vqa_adapter import ImageEntry, prepare_run, read_run, verify_source  # noqa: E402

ZIP = ROOT / "artifacts/heldout_complete_v9/heldout-images.zip"
GENERATION = ROOT / "artifacts/heldout_complete_v9/generation.json"
SOURCE = ROOT / "data/external/T2I-CompBench"
CKPT = ROOT / "data/external/blip/model_base_vqa_capfilt_large.pth"
BERT = ROOT / "data/raw/reno-staging/bert_tokenizer"
PUBLISHED = ROOT / "artifacts/kaggle_vqa_v9_primary/vqa_summary.json"


def _patch_evaluator(work: Path, device: str, checkpoint: Path, bert_dir: Path) -> None:
    edits = {
        "BLIP_vqa.py": [
            ("reward = torch.zeros((sample_num, np_index)).to(device='cuda')",
             f"reward = torch.zeros((sample_num, np_index)).to(device={device!r})"),
        ],
        "BLIP/train_vqa_func.py": [
            ("    device = 'cuda'\n", f"    device = {device!r}\n"),
            (
                "    config = yaml.load(open(config, 'r'), Loader=yaml.Loader)\n",
                "    from ruamel.yaml import YAML as _RuamelYAML\n"
                "    from pathlib import Path as _Path\n"
                "    _ry = _RuamelYAML(typ='safe')\n"
                "    config = _ry.load(_Path(config).read_text())\n"
                "    for _k in ('init_lr', 'min_lr', 'weight_decay'):\n"
                "        if _k in config:\n"
                "            config[_k] = float(config[_k])\n",
            ),
            (
                "    yaml.dump(config, open(os.path.join(output_dir, 'config.yaml'), 'w'))\n",
                "    _ry.dump(config, _Path(os.path.join(output_dir, 'config.yaml')))\n",
            ),
        ],
        "models/med.py": [
            (
                "from transformers.modeling_utils import (\n"
                "    PreTrainedModel,\n"
                "    apply_chunking_to_forward,\n"
                "    find_pruneable_heads_and_indices,\n"
                "    prune_linear_layer,\n"
                ")",
                "from transformers.modeling_utils import PreTrainedModel\n"
                "try:\n"
                "    from transformers.modeling_utils import (\n"
                "        apply_chunking_to_forward,\n"
                "        find_pruneable_heads_and_indices,\n"
                "        prune_linear_layer,\n"
                "    )\n"
                "except ImportError:\n"
                "    from transformers.pytorch_utils import (\n"
                "        apply_chunking_to_forward,\n"
                "        find_pruneable_heads_and_indices,\n"
                "        prune_linear_layer,\n"
                "    )\n",
            ),
        ],
        "models/blip.py": [
            ("tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')",
             f"tokenizer = BertTokenizer.from_pretrained({str(bert_dir)!r}, local_files_only=True)"),
            ("checkpoint = torch.load(url_or_filename, map_location='cpu')",
             "checkpoint = torch.load(url_or_filename, map_location='cpu', weights_only=True)"),
            ("checkpoint = torch.load(cached_file, map_location='cpu')",
             "raise RuntimeError('Network checkpoint loading is disabled')"),
        ],
        "models/vit.py": [
            ("from fairscale.nn.checkpoint.checkpoint_activations import checkpoint_wrapper",
             "def checkpoint_wrapper(module, *args, **kwargs):\n    return module"),
        ],
        "configs/vqa.yaml": [
            ("'https://storage.googleapis.com/sfr-vision-language-research/BLIP/models/model_base_vqa_capfilt_large.pth'",
             json.dumps(str(checkpoint))),
        ],
    }
    for relative, pairs in edits.items():
        path = work / relative
        text = path.read_text(encoding="utf-8")
        for old, new in pairs:
            if text.count(old) != 1:
                raise ValueError(f"unexpected source pattern in {relative}: {old[:60]!r}")
            text = text.replace(old, new)
        path.write_text(text, encoding="utf-8")


def _pick_device(prefer: str | None) -> str:
    import torch

    if prefer:
        return prefer
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--categories", nargs="+", default=["texture"], choices=["color", "shape", "texture"])
    ap.add_argument("--methods", nargs="+", default=["random", "teacher", "m1", "m2"])
    ap.add_argument("--device", default=None)
    ap.add_argument("--np-num", type=int, default=8)
    ap.add_argument("--limit-per-run", type=int, default=0, help="If >0, only first N images per category×method (smoke)")
    args = ap.parse_args()

    device = _pick_device(args.device)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = ROOT / f"artifacts/heldout_vqa_recompute_{stamp}"
    out.mkdir(parents=True, exist_ok=False)
    images_root = out / "heldout-images"
    images_root.mkdir()
    print(f"device={device} out={out}", flush=True)

    gen = json.loads(GENERATION.read_text())
    records = [
        r for r in gen["records"]
        if r["category"] in args.categories and r["method"] in args.methods
    ]
    if not records:
        raise SystemExit("no records matched filters")

    needed_pairs = sorted({Path(r["image_path"]).parent.name for r in records})
    print(f"extracting {len(needed_pairs)} groups", flush=True)
    with zipfile.ZipFile(ZIP) as zf:
        for pair in needed_pairs:
            for method in args.methods:
                name = f"{pair}/{method}.png"
                dest = images_root / name
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(zf.read(name))

    verify_source(SOURCE)
    # private evaluator copy (mkdtemp creates the parent; copytree needs a new leaf)
    eval_root = Path(tempfile.mkdtemp(prefix="riml_blip_eval_"))
    eval_work = eval_root / "BLIPvqa_eval"
    shutil.copytree(SOURCE / "BLIPvqa_eval", eval_work, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    _patch_evaluator(eval_work, device, CKPT.resolve(), BERT.resolve())

    groups: dict[tuple[str, str], list[ImageEntry]] = {}
    for row in records:
        pair = Path(row["image_path"]).parent.name
        method = row["method"]
        local = images_root / pair / f"{method}.png"
        entry = ImageEntry(
            row["prompt_id"],
            row["prompt"],
            str(row["seed"]),
            hashlib.sha256(f"{row['prompt_id']}\0{row['seed']}\0{method}".encode()).hexdigest(),
            str(local.resolve()),
            method,
            row["category"],
            row["group_id"],
        )
        groups.setdefault((row["category"], method), []).append(entry)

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

    table: dict[str, dict[str, float]] = {}
    for name, stats in audited.items():
        cat, meth = name.split("-", 1)
        table.setdefault(cat, {})[meth] = stats["official_mean"]

    # equal-cat only if all three categories present for each method
    equal_cat = {}
    if set(args.categories) >= {"color", "shape", "texture"}:
        for m in args.methods:
            equal_cat[m] = sum(table[c][m] for c in ("color", "shape", "texture")) / 3.0

    published = json.loads(PUBLISHED.read_text()) if PUBLISHED.is_file() else None
    compare = {}
    if published:
        for name, stats in audited.items():
            old = ((published.get("audited") or {}).get(name) or {}).get("official_mean")
            if old is not None:
                compare[name] = {
                    "old": old,
                    "new": stats["official_mean"],
                    "abs_delta": abs(stats["official_mean"] - old),
                }

    summary = {
        "schema": "heldout-vqa-recompute-v1",
        "ts": datetime.now(timezone.utc).isoformat(),
        "device": device,
        "categories": args.categories,
        "methods": args.methods,
        "np_num": args.np_num,
        "limit_per_run": args.limit_per_run,
        "audited": audited,
        "by_category_method": table,
        "equal_cat": equal_cat,
        "compare_to_v9_primary": compare,
        "m3_note": "M3 omitted; generation soft-failed (720 invalid images, val MSE≈1587.7).",
        "limitations": [
            "Compatibility-adapted BLIP-VQA on local device; official CUDA numerical equivalence unverified.",
            "Private evaluator copy with CUDA→device and offline checkpoint patches.",
        ],
    }
    (out / "vqa_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)
    shutil.rmtree(eval_root, ignore_errors=True)


if __name__ == "__main__":
    main()
