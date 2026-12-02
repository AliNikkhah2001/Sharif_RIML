#!/usr/bin/env python3
"""CPU plan for the follow-on equal-cat BLIP-VQA. Does not score images.

Phase A (notebooks/kaggle_short_reno_gate) writes 15 identity/best PNGs, one
seed each. Those files are a binding screen. Equal-cat is the mean of the
color, shape, and texture means, and each category mean is the mean of five
prompt means over 12 seeds (60 images). Random is 0.6135. Teacher is 0.7427.

The official scorer is data/external/T2I-CompBench/BLIPvqa_eval/BLIP_vqa.py.
It places the score tensor on CUDA and loads spaCy en_core_web_sm. The default
plan path does not import that script, BLIP, spaCy, or torch.

``--dry-run`` loads spaCy ``en_core_web_sm`` and checks that the local
checkpoint is the zip ``load_checkpoint`` would open. It reads the zip pickle
header only. It does not call ``torch.load``, does not build the BLIP model,
and does not move anything onto MPS or CUDA.

``--print-score-command`` prints the CUDA command for after Phase A binds.
Running that command is a later step. This file never runs the 180-image eval.
"""
from __future__ import annotations

import argparse
import json
import pickletools
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "notebooks" / "kaggle_short_reno_gate"))

from short_reno_gate_entry import (  # noqa: E402
    BINDING_NOUNS,
    GATE_DIGEST,
    GATE_PROMPTS,
    N_POINTS,
    PIPE_SEED,
    gate_digest,
    seed_for,
)

WEIGHT = ROOT / "data/external/blip/model_base_vqa_capfilt_large.pth"
EXPECTED_BYTES = 1_446_244_375
EXPECTED_MD5 = "b9f70c47b9d18477a31fd65f5fa364a1"
MANIFEST = ROOT / "artifacts/mapper_real_export_v1/manifest.json"
OUT = ROOT / "artifacts/equal_cat_blip_vqa_followon/plan.json"
DRY_OUT = ROOT / "artifacts/equal_cat_blip_vqa_followon/dry_run.json"
SEED_GRID = ROOT / "artifacts/equal_cat_blip_vqa_followon/seed_grid.json"
OFFICIAL_DIR = ROOT / "data/external/T2I-CompBench/BLIPvqa_eval"
OFFICIAL_SCRIPT = OFFICIAL_DIR / "BLIP_vqa.py"
OFFICIAL_YAML = OFFICIAL_DIR / "configs/vqa.yaml"
PRETRAINED_URL = (
    "https://storage.googleapis.com/sfr-vision-language-research/BLIP/"
    "models/model_base_vqa_capfilt_large.pth"
)
RANDOM_EQUAL_CAT = 0.6135
TEACHER_EQUAL_CAT = 0.7427
SEEDS_PER_PROMPT = 12


def _weight_status() -> dict:
    if not WEIGHT.is_file():
        return {"status": "missing", "path": str(WEIGHT), "bytes": 0}
    size = WEIGHT.stat().st_size
    status = "size_ok_md5_not_recomputed" if size == EXPECTED_BYTES else "size_mismatch"
    return {
        "status": status,
        "path": str(WEIGHT.relative_to(ROOT)),
        "bytes": size,
        "expected_bytes": EXPECTED_BYTES,
        "expected_md5": EXPECTED_MD5,
        "loaded": False,
    }


def _validation_seeds() -> list[dict]:
    if gate_digest() != GATE_DIGEST:
        raise RuntimeError("gate digest drifted")
    if not MANIFEST.is_file():
        raise FileNotFoundError(MANIFEST)
    rows = json.loads(MANIFEST.read_text())["prompts"]
    by_id = {row["id"]: row for row in rows if row.get("split") == "validation"}
    planned = []
    for row in GATE_PROMPTS:
        source = by_id.get(row["prompt_id"])
        if source is None:
            raise RuntimeError(f"missing validation row {row['prompt_id']}")
        if source.get("text") != row["text"] or source.get("category") != row["category"]:
            raise RuntimeError(f"manifest text drifted for {row['prompt_id']}")
        seeds = source.get("noise_seeds")
        if not isinstance(seeds, list) or len(seeds) != SEEDS_PER_PROMPT or len(set(seeds)) != SEEDS_PER_PROMPT:
            raise RuntimeError(f"{row['prompt_id']} does not have 12 unique noise seeds")
        planned.append(
            {
                "prompt_id": row["prompt_id"],
                "category": row["category"],
                "text": row["text"],
                "noise_seeds": list(seeds),
                "phase_a_seed_is_not_one_of_these": True,
            }
        )
    return planned


def post_gate_score_command() -> str:
    """CUDA scoring command. ``<OUT>`` is one prepare_run directory, not a score."""
    root = str(ROOT)
    weight = str(WEIGHT)
    return f"""# Post-gate official BLIP-VQA. Do not run this until Phase A binds
# (bird on color_val:136, square tin on shape_val:83, separate volcano on shape_val:181)
# and the 12 manifest seeds have been decoded to 180 PNGs.
# CUDA only. Do not run it on MPS, and do not run it while short_tto_mps_v3 is alive.
# Do not edit the hashed checkout file configs/vqa.yaml. This copy is disposable.
# <OUT> is a new absolute directory from src/t2i_blip_vqa_adapter.py prepare_run
# (one category and one method). Repeat for color, shape, and texture.
# Equal-cat is the mean of those three category means. It clears 0.6135 only if
# that mean is above 0.6135. Fifteen Phase A images are not this mean.
set -euo pipefail
ROOT="{root}"
WEIGHT="{weight}"
SRC="$ROOT/data/external/T2I-CompBench/BLIPvqa_eval"
WORK="$(mktemp -d)/BLIPvqa_eval"
cp -R "$SRC" "$WORK"
python3 -c 'from pathlib import Path; import sys; p=Path(sys.argv[1]); t=p.read_text(); old=sys.argv[2]; new=sys.argv[3];
assert t.count(old)==1, "pretrained URL missing"; p.write_text(t.replace(old, new))' \\
  "$WORK/configs/vqa.yaml" \\
  {PRETRAINED_URL!r} \\
  "$WEIGHT"
cd "$WORK" && python3 BLIP_vqa.py --out_dir "<OUT>" --np_num 8
"""


def inspect_checkpoint(path: Path | None = None) -> dict:
    """Confirm the zip load path without torch.load or a device transfer."""
    path = WEIGHT if path is None else path
    result = {
        "path": str(path),
        "torch_load_called": False,
        "tensors_materialized": False,
        "device": "none",
        "mps_touched": False,
        "cuda_touched": False,
    }
    if not path.is_file():
        result.update({"ok": False, "reason": "missing", "bytes": 0})
        return result
    size = path.stat().st_size
    result["bytes"] = size
    result["expected_bytes"] = EXPECTED_BYTES
    result["size_ok"] = size == EXPECTED_BYTES
    with path.open("rb") as handle:
        magic = handle.read(2)
    if magic != b"PK":
        result.update({"ok": False, "reason": "not_a_torch_zip"})
        return result
    try:
        with zipfile.ZipFile(path) as archive:
            names = archive.namelist()
            pkl_name = next((name for name in names if name.endswith("data.pkl")), None)
            if pkl_name is None:
                result.update({"ok": False, "reason": "no_data_pkl", "zip_members": len(names)})
                return result
            blob = archive.read(pkl_name)
    except zipfile.BadZipFile:
        result.update({"ok": False, "reason": "bad_zip"})
        return result
    saw_model = False
    saw_cls = False
    saw_cpu = False
    scanned = 0
    try:
        for _op, arg, _pos in pickletools.genops(blob):
            scanned += 1
            if arg == "model":
                saw_model = True
            elif arg == "visual_encoder.cls_token":
                saw_cls = True
            elif arg == "cpu":
                saw_cpu = True
            if saw_model and saw_cls and saw_cpu:
                break
            if scanned > 5000:
                break
    except ValueError as exc:
        result.update({"ok": False, "reason": f"pickle_header_unreadable: {exc}"})
        return result
    result.update({
        "ok": bool(result["size_ok"] and saw_model and saw_cls and saw_cpu),
        "reason": (
            "load_path_ok"
            if result["size_ok"] and saw_model and saw_cls and saw_cpu
            else "size_mismatch"
            if not result["size_ok"]
            else "header_mismatch"
        ),
        "data_pkl_bytes": len(blob),
        "pickle_ops_scanned": scanned,
        "has_model_key": saw_model,
        "has_visual_encoder_cls_token": saw_cls,
        "storage_marker_cpu": saw_cpu,
        "official_load_checkpoint_would_open": path.is_file(),
    })
    return result


def spacy_ready() -> dict:
    """Import en_core_web_sm and chunk the three binding prompts. No images."""
    prompts = [
        {"prompt_id": "color_val:136", "text": "a brown bird and a blue bear"},
        {"prompt_id": "shape_val:83", "text": "a round cookie and a square tin"},
        {"prompt_id": "shape_val:181", "text": "a pyramidal mountain and a conical volcano"},
    ]
    try:
        import spacy
    except ImportError as exc:
        return {"ok": False, "reason": f"spacy_import_failed: {exc}", "model": "en_core_web_sm"}
    try:
        nlp = spacy.load("en_core_web_sm")
    except Exception as exc:
        return {
            "ok": False,
            "reason": f"en_core_web_sm_missing: {exc}",
            "model": "en_core_web_sm",
            "spacy_version": getattr(spacy, "__version__", None),
        }
    chunks = []
    for row in prompts:
        doc = nlp(row["text"])
        chunks.append({
            "prompt_id": row["prompt_id"],
            "text": row["text"],
            "noun_chunks": [chunk.text for chunk in doc.noun_chunks],
        })
    return {
        "ok": True,
        "reason": "en_core_web_sm_loaded",
        "model": "en_core_web_sm",
        "spacy_version": spacy.__version__,
        "model_version": nlp.meta.get("version"),
        "binding_prompt_chunks": chunks,
        "images_scored": 0,
    }


def yaml_pretrained_pointer() -> dict:
    if not OFFICIAL_YAML.is_file():
        return {"ok": False, "reason": "missing_vqa_yaml"}
    text = OFFICIAL_YAML.read_text()
    return {
        "ok": text.count(PRETRAINED_URL) == 1,
        "path": str(OFFICIAL_YAML.relative_to(ROOT)),
        "pretrained_url": PRETRAINED_URL,
        "url_count": text.count(PRETRAINED_URL),
        "hashed_file_left_unedited": True,
        "local_substitute": str(WEIGHT.relative_to(ROOT)),
    }


def run_dry_checks() -> dict:
    checkpoint = inspect_checkpoint()
    spacy_status = spacy_ready()
    yaml_status = yaml_pretrained_pointer()
    ok = bool(checkpoint.get("ok") and spacy_status.get("ok") and yaml_status.get("ok"))
    torch_default_device = None
    if "torch" in sys.modules:
        import torch
        get_device = getattr(torch, "get_default_device", None)
        torch_default_device = str(get_device()) if get_device else "unreported"
    return {
        "schema": "equal-cat-blip-vqa-dry-run-v1",
        "ts": datetime.now(timezone.utc).isoformat(),
        "ok": ok,
        "ran_vqa": False,
        "clears_random_0_6135": False,
        "n_images_scored": 0,
        "torch_imported": "torch" in sys.modules,
        "torch_default_device": torch_default_device,
        "torch_note": (
            "Importing spaCy also imports torch when it is installed. "
            "This check does not allocate a tensor and does not call to('mps') or to('cuda')."
        ),
        "blip_vqa_imported": "BLIP_vqa" in sys.modules or "models.blip_vqa" in sys.modules,
        "checkpoint": checkpoint,
        "spacy": spacy_status,
        "vqa_yaml": yaml_status,
        "post_gate_score_command": post_gate_score_command(),
        "dry_run_command": ".venv-tto/bin/python src/equal_cat_blip_vqa_followon.py --dry-run",
    }


def build_seed_grid(prompts: list[dict] | None = None) -> dict:
    """Flat 180-row grid. Does not decode images and does not score BLIP."""
    prompts = _validation_seeds() if prompts is None else prompts
    rows = []
    phase_a_overlap = []
    for index, row in enumerate(prompts):
        phase_seed = seed_for(index)
        for seed_index, seed in enumerate(row["noise_seeds"]):
            seed_text = str(int(seed))
            if int(seed_text) == phase_seed:
                phase_a_overlap.append({"prompt_id": row["prompt_id"], "noise_seed": seed_text})
            rows.append(
                {
                    "category": row["category"],
                    "prompt_id": row["prompt_id"],
                    "text": row["text"],
                    "noise_seed": seed_text,
                    "seed_index": seed_index,
                    "phase_a_seed": phase_seed,
                    "phase_a_seed_is_not_this_seed": int(seed_text) != phase_seed,
                    "pipeline_seed": PIPE_SEED,
                    "n_points": N_POINTS,
                    "mode": "joint",
                    "guidance_scale": 0.0,
                    "num_inference_steps": 1,
                    "resolution": 512,
                    "image_exists": False,
                    "blip_scored": False,
                }
            )
    per_category = {name: sum(1 for row in rows if row["category"] == name) for name in ("color", "shape", "texture")}
    if per_category != {"color": 60, "shape": 60, "texture": 60} or len(rows) != 180:
        raise RuntimeError(f"seed grid counts {per_category} n={len(rows)}")
    if len({(row["prompt_id"], row["noise_seed"]) for row in rows}) != 180:
        raise RuntimeError("duplicate prompt/seed in the expansion grid")
    return {
        "schema": "compbench-gate-seed-expansion-v1",
        "ts": datetime.now(timezone.utc).isoformat(),
        "gate_digest_sha256": GATE_DIGEST,
        "do_not_generate_until_phase_a_noun_gate_passes": True,
        "generate_now": False,
        "ran_vqa": False,
        "clears_random_0_6135": False,
        "equal_cat_random": RANDOM_EQUAL_CAT,
        "equal_cat_teacher": TEACHER_EQUAL_CAT,
        "n_images": 180,
        "per_category": per_category,
        "phase_a_seed_overlaps": phase_a_overlap,
        "latent_init": (
            "For each noise_seed, draw CPU float32 torch.randn([1, 4, 64, 64]) with "
            "Generator.manual_seed(int(noise_seed)), then cast to CUDA float16. "
            "Pipeline generator seed stays 2718, guidance 0, one step, 512. "
            f"Same joint n_points={N_POINTS} trajectory as Phase A. Do not start this while "
            "GPU remaining is 0 or while short_tto_mps_v3 holds MPS."
        ),
        "rows": rows,
    }


def build_plan() -> dict:
    prompts = _validation_seeds()
    per_category = {name: sum(1 for row in prompts if row["category"] == name) for name in ("color", "shape", "texture")}
    if per_category != {"color": 5, "shape": 5, "texture": 5}:
        raise RuntimeError(f"category counts {per_category}")
    return {
        "schema": "equal-cat-blip-vqa-followon-v1",
        "ts": datetime.now(timezone.utc).isoformat(),
        "ran_vqa": False,
        "clears_random_0_6135": False,
        "equal_cat_random": RANDOM_EQUAL_CAT,
        "equal_cat_teacher": TEACHER_EQUAL_CAT,
        "weights": _weight_status(),
        "official_script": str(OFFICIAL_SCRIPT.relative_to(ROOT)),
        "official_script_device": "cuda",
        "official_script_note": (
            "BLIP_vqa.py builds the score tensor with device='cuda' and loads spaCy "
            "en_core_web_sm. Do not execute it in this process. Do not move it onto MPS "
            "while short_tto_mps_v3 is alive."
        ),
        "spacy_model": "en_core_web_sm",
        "dry_run_command": ".venv-tto/bin/python src/equal_cat_blip_vqa_followon.py --dry-run",
        "post_gate_score_command": post_gate_score_command(),
        "adapter": "src/t2i_blip_vqa_adapter.py prepare_run then, on CUDA only, BLIP_vqa.py --np_num 8",
        "equal_cat_definition": (
            "For each category, average the 12 seed scores inside each prompt, then average "
            "the five prompt means. Equal-cat is the mean of the color, shape, and texture means. "
            "Promote only if that mean is above 0.6135 and the images were looked at."
        ),
        "phase_a_is_not_this_score": {
            "images": "15 identity/best pairs from notebooks/kaggle_short_reno_gate",
            "scores_json": "short_reno_gate/scores.json",
            "why": "One seed per prompt is the binding screen. It is not 60 images per category.",
        },
        "expand_to_12_seeds_only_after_phase_a_binds": {
            "pass_rule": (
                "Read Phase A identity vs best. Continue only if color_val:136 shows the bird, "
                "shape_val:83 shows a square tin, and shape_val:181 shows a separate volcano."
            ),
            "binding_nouns": BINDING_NOUNS,
            "latent_init": (
                "For each noise_seeds entry, draw CPU float32 torch.randn([1, 4, 64, 64]) "
                "with Generator.manual_seed(int(seed)), then cast to CUDA float16. "
                "Pipeline generator seed stays 2718, guidance 0, one step, 512. "
                f"Same joint n_points={N_POINTS} trajectory as Phase A."
            ),
            "grid": "5 prompts x 12 seeds = 60 images in each of color, shape, texture",
            "n_images": 180,
        "seeds_per_prompt": SEEDS_PER_PROMPT,
        "prompts": prompts,
        "flat_grid": "artifacts/equal_cat_blip_vqa_followon/seed_grid.json",
    },
    "do_not_score_phase_a_images_as_equal_cat": True,
}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="load spaCy and inspect the checkpoint zip header; do not score images",
    )
    parser.add_argument(
        "--print-score-command",
        action="store_true",
        help="print the CUDA post-gate command and exit",
    )
    args = parser.parse_args(argv)
    if args.print_score_command:
        print(post_gate_score_command(), end="")
        return 0
    plan = build_plan()
    grid = build_seed_grid(plan["expand_to_12_seeds_only_after_phase_a_binds"]["prompts"])
    OUT.parent.mkdir(parents=True, exist_ok=True)
    SEED_GRID.write_text(json.dumps(grid, indent=2) + "\n")
    summary = {
        "wrote": str(OUT.relative_to(ROOT)),
        "seed_grid": str(SEED_GRID.relative_to(ROOT)),
        "n_seed_rows": grid["n_images"],
        "phase_a_seed_overlaps": len(grid["phase_a_seed_overlaps"]),
        "generate_now": False,
        "weight_status": plan["weights"]["status"],
        "n_prompts": len(plan["expand_to_12_seeds_only_after_phase_a_binds"]["prompts"]),
        "seeds_per_prompt": SEEDS_PER_PROMPT,
        "ran_vqa": False,
        "clears_random_0_6135": False,
    }
    if args.dry_run:
        report = run_dry_checks()
        plan["dry_run_ok"] = report["ok"]
        plan["ran_vqa"] = False
        DRY_OUT.write_text(json.dumps(report, indent=2) + "\n")
        summary["dry_run_ok"] = report["ok"]
        summary["dry_run"] = str(DRY_OUT.relative_to(ROOT))
        summary["spacy"] = report["spacy"]["reason"]
        summary["checkpoint"] = report["checkpoint"]["reason"]
        summary["torch_load_called"] = False
        summary["n_images_scored"] = 0
    OUT.write_text(json.dumps(plan, indent=2) + "\n")
    print(json.dumps(summary), flush=True)
    if args.dry_run and not summary.get("dry_run_ok"):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
