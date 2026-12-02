#!/usr/bin/env python3
"""Union of finished v2 and v3 short-TTO pairs, deduped by prompt_id.

Trains only after ``artifacts/short_tto_mps_v3/summary.json`` exists, so a
partial v3 run is not fit. CPU only. ImageReward targets cannot clear
held-out Equal-cat BLIP-VQA (random 0.6135). v2 holdout was already −10.1%.

Collision rule: load v2, then v3. Keep v3 only when its latent MSE is
strictly larger. Ties stay on v2 (10 ImageReward steps versus v3's 8).
Rows are then sorted in the 15-gate prompt order and the existing last
``n // 4`` split is applied to that order.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "notebooks" / "kaggle_short_tto_priority"))

from amortize_tto_targets import load_pair_records, split_records, train_once  # noqa: E402
from short_tto_entry import GATE_PROMPTS  # noqa: E402

CODE_VERSION = "amortize-tto-union-v1"
RANDOM_EQUAL_CAT = 0.6135
V2_HOLDOUT_RELATIVE = -0.10117638931752301


def gate_ids() -> list[str]:
    return [row["prompt_id"] for row in GATE_PROMPTS]


def _mse(row: dict) -> float:
    return float(torch.mean((row["z0"] - row["z1"]) ** 2))


def tag_source(rows: list[dict], source: str) -> list[dict]:
    tagged = []
    seen = set()
    for row in rows:
        prompt_id = row.get("prompt_id")
        if prompt_id in seen:
            raise ValueError(f"duplicate prompt_id {prompt_id} inside {source}")
        if prompt_id:
            seen.add(prompt_id)
        item = dict(row)
        item["source"] = source
        item["source_stem"] = row["stem"]
        item["latent_mse"] = _mse(row)
        tagged.append(item)
    return tagged


def dedupe_by_prompt_id(v2_rows: list[dict], v3_rows: list[dict]) -> tuple[list[dict], list[dict]]:
    """Keep one row per prompt_id. v3 replaces v2 only on a strictly larger latent MSE."""
    kept: dict[str, dict] = {}
    order: list[str] = []
    dropped: list[dict] = []
    for row in list(v2_rows) + list(v3_rows):
        prompt_id = row.get("prompt_id")
        key = prompt_id or f"{row['source']}:{row['source_stem']}"
        if key not in kept:
            kept[key] = row
            order.append(key)
            continue
        previous = kept[key]
        if row["latent_mse"] > previous["latent_mse"]:
            dropped.append(_drop_record(previous, "smaller_latent_mse"))
            kept[key] = row
        else:
            reason = "tie_keeps_v2" if row["latent_mse"] == previous["latent_mse"] else "smaller_latent_mse"
            dropped.append(_drop_record(row, reason))
    return [kept[key] for key in order], dropped


def _drop_record(row: dict, reason: str) -> dict:
    return {
        "prompt_id": row.get("prompt_id"),
        "source": row.get("source"),
        "source_stem": row.get("source_stem"),
        "latent_mse": row.get("latent_mse"),
        "reason": reason,
    }


def order_for_split(rows: list[dict], ids: list[str] | None = None) -> list[dict]:
    """Canonical gate order, then any prompt that is not one of the 15."""
    ids = gate_ids() if ids is None else ids
    index = {prompt_id: position for position, prompt_id in enumerate(ids)}

    def sort_key(row: dict) -> tuple:
        prompt_id = row.get("prompt_id") or ""
        if prompt_id in index:
            return (0, index[prompt_id], prompt_id)
        return (1, 10**9, prompt_id)

    ordered = []
    for position, row in enumerate(sorted(rows, key=sort_key)):
        item = dict(row)
        item["stem"] = f"{position:02d}"
        ordered.append(item)
    return ordered


def build_config(v3_summary: Path, out: Path) -> dict:
    return {
        "schema": "amortize-tto-union-config-v1",
        "code_version": CODE_VERSION,
        "ts": datetime.now(timezone.utc).isoformat(),
        "sources": {
            "v2": "artifacts/short_tto_mps_v2/images",
            "v3": "artifacts/short_tto_mps_v3/images",
        },
        "wait_for": str(v3_summary),
        "out": str(out),
        "dedupe": "prompt_id; keep v3 only when latent MSE is strictly larger; ties keep v2",
        "split_order": "canonical 15-gate order, then last n//4 via amortize_tto_targets.split_records",
        "device": "cpu",
        "clears_random_0_6135": False,
        "equal_cat_random": RANDOM_EQUAL_CAT,
        "v2_holdout_relative_improvement": V2_HOLDOUT_RELATIVE,
        "expectation": (
            "Control fit on ImageReward short-TTO latents. v2 holdout was -10.1% versus identity. "
            "This union is not a path to Equal-cat BLIP-VQA."
        ),
    }


def _annotate(summary: dict, dropped: list[dict], rows: list[dict]) -> dict:
    summary = dict(summary)
    summary["schema"] = "amortize-tto-union-v1"
    summary["code_version"] = CODE_VERSION
    summary["clears_random_0_6135"] = False
    summary["equal_cat_random"] = RANDOM_EQUAL_CAT
    summary["not_a_promotion"] = True
    summary["split_order"] = "canonical_gate_then_last_n_over_4"
    summary["sources"] = sorted({row["source"] for row in rows})
    summary["prompt_ids"] = [row["prompt_id"] for row in rows]
    summary["kept"] = [
        {
            "stem": row["stem"],
            "prompt_id": row["prompt_id"],
            "source": row["source"],
            "source_stem": row["source_stem"],
            "latent_mse": row["latent_mse"],
        }
        for row in rows
    ]
    summary["dropped"] = dropped
    summary["n_dropped"] = len(dropped)
    summary["expectation"] = (
        "ImageReward latent fit. Cannot clear held-out Equal-cat 0.6135. "
        f"v2 holdout relative was {V2_HOLDOUT_RELATIVE:.4f}."
    )
    return summary


def fit_union(v2_dir: Path, v3_dir: Path, out: Path) -> dict:
    v2_rows = tag_source(load_pair_records(v2_dir), "v2")
    v3_rows = tag_source(load_pair_records(v3_dir), "v3")
    merged, dropped = dedupe_by_prompt_id(v2_rows, v3_rows)
    ordered = order_for_split(merged)
    if len(ordered) < 4:
        raise RuntimeError(f"union has {len(ordered)} pairs; need 4 before a holdout fit")
    summary = train_once(ordered, out)
    summary = _annotate(summary, dropped, ordered)
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def _summary_ready(path: Path) -> bool:
    if not path.is_file():
        return False
    try:
        payload = json.loads(path.read_text())
    except json.JSONDecodeError:
        return False
    return isinstance(payload, dict) and payload.get("n_ok") is not None


def self_check() -> None:
    ids = gate_ids()
    if ids[0] != "color_val:12" or ids[-1] != "texture_val:72" or len(ids) != 15:
        raise AssertionError("gate order drifted")

    def row(stem: str, prompt_id: str, delta: float) -> dict:
        generator = torch.Generator().manual_seed(abs(hash(stem + prompt_id)) % (2**31))
        z0 = torch.randn(1, 4, 4, 4, generator=generator)
        return {"stem": stem, "prompt_id": prompt_id, "text": prompt_id, "z0": z0, "z1": z0 + delta}

    v2 = tag_source(
        [
            row("00", "color_val:136", 0.10),
            row("01", "texture_val:207", 0.20),
            row("02", "shape_val:181", 0.05),
        ],
        "v2",
    )
    v3 = tag_source(
        [
            row("00", "color_val:136", 0.40),
            row("01", "texture_val:207", 0.20),
            row("02", "color_val:12", 0.15),
        ],
        "v3",
    )
    # Recompute latent mse from tensors so the fixture does not depend on hash salt.
    for item, delta in zip(v2, (0.10, 0.20, 0.05)):
        item["z1"] = item["z0"] + delta
        item["latent_mse"] = _mse(item)
    for item, delta in zip(v3, (0.40, 0.20, 0.15)):
        item["z1"] = item["z0"] + delta
        item["latent_mse"] = _mse(item)
    kept, dropped = dedupe_by_prompt_id(v2, v3)
    by_id = {item["prompt_id"]: item for item in kept}
    if by_id["color_val:136"]["source"] != "v3":
        raise AssertionError("larger v3 mse must replace v2")
    if by_id["texture_val:207"]["source"] != "v2":
        raise AssertionError("tie must keep v2")
    if by_id["shape_val:181"]["source"] != "v2" or by_id["color_val:12"]["source"] != "v3":
        raise AssertionError("unique prompts must both survive")
    if len(kept) != 4 or len(dropped) != 2:
        raise AssertionError(f"dedupe counts {len(kept)} {len(dropped)}")
    ordered = order_for_split(kept, ids)
    got = [item["prompt_id"] for item in ordered]
    if got != ["color_val:12", "color_val:136", "shape_val:181", "texture_val:207"]:
        raise AssertionError(f"gate order failed: {got}")
    if [item["stem"] for item in ordered] != ["00", "01", "02", "03"]:
        raise AssertionError("stems were not reassigned")
    train_rows, val_rows, mode = split_records(ordered)
    if mode != "held_out_temporal" or [row["prompt_id"] for row in val_rows] != ["texture_val:207"]:
        raise AssertionError(f"holdout {mode} {[row['prompt_id'] for row in val_rows]}")
    if {row["prompt_id"] for row in train_rows} & {row["prompt_id"] for row in val_rows}:
        raise AssertionError("holdout leaked")
    print(json.dumps({"self_check": "ok", "n_kept": len(kept), "val": val_rows[0]["prompt_id"]}), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v2-dir", type=Path, default=ROOT / "artifacts/short_tto_mps_v2/images")
    parser.add_argument("--v3-dir", type=Path, default=ROOT / "artifacts/short_tto_mps_v3/images")
    parser.add_argument("--v3-summary", type=Path, default=ROOT / "artifacts/short_tto_mps_v3/summary.json")
    parser.add_argument("--out", type=Path, default=ROOT / "artifacts/amortize_tto_union")
    parser.add_argument("--poll-sec", type=int, default=180)
    parser.add_argument("--watch", action="store_true")
    parser.add_argument("--self-check", action="store_true")
    args = parser.parse_args()
    if args.self_check:
        self_check()
        return
    args.out.mkdir(parents=True, exist_ok=True)
    config = build_config(args.v3_summary, args.out)
    (args.out / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    if not args.watch:
        print(json.dumps({"wrote": str(args.out / "config.json"), "waiting": False}), flush=True)
        return
    while True:
        n_v2 = len(list(args.v2_dir.glob("*_latents.pt")))
        n_v3 = len(list(args.v3_dir.glob("*_latents.pt")))
        ready = _summary_ready(args.v3_summary)
        print(
            f"{datetime.now(timezone.utc).isoformat()} v2_pairs={n_v2} v3_pairs={n_v3} v3_summary={ready}",
            flush=True,
        )
        if ready:
            summary = fit_union(args.v2_dir, args.v3_dir, args.out)
            brief = {
                "n_pairs": summary["n_pairs"],
                "n_dropped": summary["n_dropped"],
                "relative_improvement": summary["relative_improvement"],
                "beats_identity": summary["beats_identity"],
                "clears_random_0_6135": False,
                "val_prompt_ids": summary["val_prompt_ids"],
            }
            print(json.dumps(brief), flush=True)
            print("union_fit_done", flush=True)
            return
        time.sleep(args.poll_sec)


if __name__ == "__main__":
    main()
