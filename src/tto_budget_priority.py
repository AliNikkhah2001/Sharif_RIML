#!/usr/bin/env python3
"""Rank landed teacher pairs for scarce short-TTO budget.

Reads record.json reward traces and initial.npy/teacher.npy only. Does not load
SD-Turbo, so it can run beside short_tto_mps_v2. Pixel MSE is joined only for
the three pairs already decoded in the identity/teacher gate. Latent MSE is the
full-set measure of how far the teacher moved z0.

Not a held-out BLIP-VQA score and not a mapper promotion.
"""
from __future__ import annotations

import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SHARDS = (
    ROOT / "artifacts/kaggle_teacher_expscale0_primary_dl/teacher-expscale-shard-0-of-2/dataset",
    ROOT / "artifacts/kaggle_teacher_expscale1_primary_dl/teacher-expscale-shard-1-of-2/dataset",
)
GATE = ROOT / "artifacts/expscale_identity_teacher_gate_2026-12-01/meta.json"
MAPPER_MANIFEST = ROOT / "artifacts/mapper_real_export_v1/manifest.json"
OUT = ROOT / "artifacts/tto_budget_priority_2026-12-01"


def _category(prompt_id: str) -> str:
    name = prompt_id.split(":", 1)[0]
    return name.split("_", 1)[0]


def _rank_desc(rows: list[dict], key: str) -> None:
    order = sorted(range(len(rows)), key=lambda i: (-rows[i][key], rows[i]["prompt_id"]))
    for rank, index in enumerate(order, start=1):
        rows[index][f"rank_{key}"] = rank


def _mean(values: list[float]) -> float:
    return float(sum(values) / len(values))


def load_pixel_mse() -> dict[tuple[str, str], float]:
    meta = json.loads(GATE.read_text())
    found = {}
    for row in meta["rows"]:
        found[(row["prompt_id"], str(row["seed"]))] = float(row["pixel_mse_identity_vs_teacher"])
    return found


def scan_pairs(pixel_mse: dict[tuple[str, str], float]) -> list[dict]:
    rows = []
    seen = set()
    for root in SHARDS:
        pairs = root / "pairs"
        folders = sorted(p for p in pairs.iterdir() if (p / "record.json").is_file())
        print(f"scanning {len(folders)} pairs under {root.parent.name}", flush=True)
        for index, folder in enumerate(folders, start=1):
            payload = json.loads((folder / "record.json").read_text())["payload"]
            record = payload["record"]
            teacher = payload["teacher"]
            trace = teacher["trace"]
            best = trace[teacher["best_index"]]
            start = trace[0]
            prompt_id = record["prompt_id"]
            seed = str(record["seed"])
            key = (prompt_id, seed)
            if key in seen:
                raise ValueError(f"duplicate pair {key}")
            seen.add(key)
            initial = np.load(folder / "initial.npy")
            target = np.load(folder / "teacher.npy")
            if initial.shape != target.shape:
                raise ValueError(f"shape mismatch {key}: {initial.shape} vs {target.shape}")
            latent_mse = float(np.mean((initial.astype(np.float64) - target.astype(np.float64)) ** 2))
            rows.append(
                {
                    "prompt_id": prompt_id,
                    "seed": seed,
                    "split": record["split"],
                    "category": _category(prompt_id),
                    "prompt": record["prompt"],
                    "latent_mse": latent_mse,
                    "weighted_lift": float(start["weighted_reward_loss"] - best["weighted_reward_loss"]),
                    "ir_loss_start": float(start["losses"]["ImageReward"]),
                    "ir_loss_best": float(best["losses"]["ImageReward"]),
                    "ir_lift": float(start["losses"]["ImageReward"] - best["losses"]["ImageReward"]),
                    "clip_loss_start": float(start["losses"]["CLIP"]),
                    "clip_lift": float(start["losses"]["CLIP"] - best["losses"]["CLIP"]),
                    "pixel_mse": pixel_mse.get(key),
                }
            )
            if index % 200 == 0:
                print(f"  {index}/{len(folders)}", flush=True)
    return rows


def official_val_ids() -> list[dict]:
    manifest = json.loads(MAPPER_MANIFEST.read_text())
    rows = [p for p in manifest["prompts"] if p.get("split") == "validation"]
    if len(rows) != 15:
        raise ValueError(f"expected 15 mapper validation prompts, found {len(rows)}")
    return rows


def v2_queue(val_rows: list[dict]) -> list[dict]:
    import torch

    generator = torch.Generator().manual_seed(1)
    chosen = torch.randperm(len(val_rows), generator=generator)[:8].tolist()
    queue = []
    for position, index in enumerate(chosen):
        row = val_rows[index]
        queue.append(
            {
                "position": position,
                "prompt_id": row["id"],
                "text": row["text"],
                "category": row["category"],
                "tto_seed": 1 + 17 * position,
            }
        )
    return queue


def aggregate(rows: list[dict], id_set: set[str] | None, split: str | None) -> list[dict]:
    grouped: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        if split is not None and row["split"] != split:
            continue
        if id_set is not None and row["prompt_id"] not in id_set:
            continue
        grouped[row["prompt_id"]].append(row)
    prompts = []
    for prompt_id, items in grouped.items():
        prompts.append(
            {
                "prompt_id": prompt_id,
                "prompt": items[0]["prompt"],
                "category": items[0]["category"],
                "split": items[0]["split"],
                "n_seeds": len(items),
                "latent_mse": _mean([item["latent_mse"] for item in items]),
                "weighted_lift": _mean([item["weighted_lift"] for item in items]),
                "ir_loss_start": _mean([item["ir_loss_start"] for item in items]),
                "ir_lift": _mean([item["ir_lift"] for item in items]),
                "clip_loss_start": _mean([item["clip_loss_start"] for item in items]),
                "clip_lift": _mean([item["clip_lift"] for item in items]),
                "pixel_mse_measured_n": sum(item["pixel_mse"] is not None for item in items),
                "pixel_mse": _mean([item["pixel_mse"] for item in items if item["pixel_mse"] is not None])
                if any(item["pixel_mse"] is not None for item in items)
                else None,
            }
        )
    _rank_desc(prompts, "latent_mse")
    _rank_desc(prompts, "ir_loss_start")
    _rank_desc(prompts, "clip_lift")
    for row in prompts:
        row["priority_latent_plus_ir"] = row["rank_latent_mse"] + row["rank_ir_loss_start"]
        row["priority_latent_plus_clip"] = row["rank_latent_mse"] + row["rank_clip_lift"]
    prompts.sort(key=lambda row: (row["priority_latent_plus_ir"], row["prompt_id"]))
    return prompts


def category_table(rows: list[dict]) -> dict:
    table = {}
    for split in ("train", "validation"):
        by_cat = {}
        for category in ("color", "shape", "texture"):
            chosen = [row for row in rows if row["split"] == split and row["category"] == category]
            if not chosen:
                continue
            by_cat[category] = {
                "n": len(chosen),
                "latent_mse": _mean([row["latent_mse"] for row in chosen]),
                "weighted_lift": _mean([row["weighted_lift"] for row in chosen]),
                "ir_loss_start": _mean([row["ir_loss_start"] for row in chosen]),
                "ir_lift": _mean([row["ir_lift"] for row in chosen]),
                "clip_lift": _mean([row["clip_lift"] for row in chosen]),
            }
        table[split] = by_cat
    return table


def pearson(xs: list[float], ys: list[float]) -> float | None:
    if len(xs) < 3:
        return None
    x = np.asarray(xs, dtype=np.float64)
    y = np.asarray(ys, dtype=np.float64)
    if float(x.std()) == 0.0 or float(y.std()) == 0.0:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def main() -> None:
    pixel = load_pixel_mse()
    rows = scan_pairs(pixel)
    if len(rows) != 871:
        raise ValueError(f"expected 871 landed pairs, found {len(rows)}")
    official = official_val_ids()
    official_ids = {row["id"] for row in official}
    queue = v2_queue(official)
    measured = [row for row in rows if row["pixel_mse"] is not None]
    if len(measured) != 3:
        raise ValueError(f"expected to join 3 pixel-MSE pairs, joined {len(measured)}")
    val_prompts = aggregate(rows, None, "validation")
    gate_prompts = aggregate(rows, official_ids, None)
    present_gate = {row["prompt_id"] for row in gate_prompts}
    missing_gate = sorted(official_ids - present_gate)
    by_id = {row["prompt_id"]: row for row in val_prompts}
    queue_annotated = []
    for item in queue:
        ranked = by_id.get(item["prompt_id"])
        queue_annotated.append({**item, "teacher_prompt": ranked})

    summary = {
        "schema": "tto-budget-priority-v1",
        "ts": datetime.now(timezone.utc).isoformat(),
        "held_out_vqa": False,
        "not_a_promotion": True,
        "n_pairs": len(rows),
        "pixel_mse_note": (
            "Pixel MSE exists for 3 already-decoded exploratory validation seeds only. "
            "No second SD-Turbo decode was run."
        ),
        "priority_rule": (
            "Among prompts, priority_latent_plus_ir is rank(mean latent MSE) + "
            "rank(mean teacher-trace ImageReward loss at step 0). Rank 1 is largest. "
            "Lower sum is the short-TTO candidate: the teacher moved z0 and identity "
            "started with a worse ImageReward loss. This is the local TTO objective, "
            "not BLIP-VQA."
        ),
        "category": category_table(rows),
        "pixel_latent_calibration": [
            {
                "prompt_id": row["prompt_id"],
                "seed": row["seed"],
                "pixel_mse": row["pixel_mse"],
                "latent_mse": row["latent_mse"],
                "ir_loss_start": row["ir_loss_start"],
                "ir_lift": row["ir_lift"],
                "clip_lift": row["clip_lift"],
                "weighted_lift": row["weighted_lift"],
            }
            for row in sorted(measured, key=lambda row: -row["pixel_mse"])
        ],
        "pair_corr_latent_vs_weighted_lift": pearson(
            [row["latent_mse"] for row in rows], [row["weighted_lift"] for row in rows]
        ),
        "pair_corr_latent_vs_ir_lift": pearson(
            [row["latent_mse"] for row in rows], [row["ir_lift"] for row in rows]
        ),
        "pair_corr_latent_vs_ir_start": pearson(
            [row["latent_mse"] for row in rows], [row["ir_loss_start"] for row in rows]
        ),
        "official_mapper_val15_present": sorted(present_gate),
        "official_mapper_val15_missing_from_teacher_shards": missing_gate,
        "validation_prompts_by_ir_priority": val_prompts,
        "official_val_prompts_found_in_teacher": gate_prompts,
        "running_short_tto_mps_v2_queue": queue_annotated,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    priority = []
    for row in val_prompts[:12]:
        priority.append(
            {
                "prompt_id": row["prompt_id"],
                "prompt": row["prompt"],
                "category": row["category"],
                "n_seeds": row["n_seeds"],
                "latent_mse": row["latent_mse"],
                "ir_loss_start": row["ir_loss_start"],
                "ir_lift": row["ir_lift"],
                "clip_lift": row["clip_lift"],
                "priority_latent_plus_ir": row["priority_latent_plus_ir"],
                "in_official_mapper_val15": row["prompt_id"] in official_ids,
            }
        )
    (OUT / "priority_prompts.json").write_text(json.dumps(priority, indent=2) + "\n")
    printable = {
        "n_pairs": summary["n_pairs"],
        "category_validation": summary["category"]["validation"],
        "pixel_latent_calibration": summary["pixel_latent_calibration"],
        "correlations": {
            "latent_vs_weighted_lift": summary["pair_corr_latent_vs_weighted_lift"],
            "latent_vs_ir_lift": summary["pair_corr_latent_vs_ir_lift"],
            "latent_vs_ir_start": summary["pair_corr_latent_vs_ir_start"],
        },
        "official_val15_missing": missing_gate,
        "top_validation": priority,
        "v2_queue": [
            {
                "position": item["position"],
                "prompt_id": item["prompt_id"],
                "priority": None
                if item["teacher_prompt"] is None
                else item["teacher_prompt"]["priority_latent_plus_ir"],
                "latent_mse": None if item["teacher_prompt"] is None else item["teacher_prompt"]["latent_mse"],
                "ir_loss_start": None
                if item["teacher_prompt"] is None
                else item["teacher_prompt"]["ir_loss_start"],
            }
            for item in queue_annotated
        ],
    }
    print(json.dumps(printable, indent=2))


if __name__ == "__main__":
    main()
