#!/usr/bin/env python3
"""Experimental Equal-cat 180 decode via clear-feat BoN (not joint ReNO teacher).

Fence
-----
* ``not_equal_cat_blip`` until official CompBench Disentangled BLIP-VQA CUDA mean
  is computed and reported.
* This is **not** the Phase-A joint 50-pt ReNO teacher protocol. It exists so that
  after the laptop Idea~A 5k bank frees CUDA we can produce the 180-PNG grid and
  *then* score it. Promotion still requires mean > 0.6135 + visual audit.

Modes
-----
* ``--stage-from-bank`` — copy existing clear-feat success PNGs for overlapping
  prompt_ids into a partial adapter layout (diagnostic; incomplete seeds).
* default — run ``massive_clear_feat_campaign.py`` with ``streams=12``, ``N`` and
  ``shortlist`` over the 15 Equal-cat prompt_ids, then stage full 180 adapter dirs.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from t2i_blip_vqa_adapter import ImageEntry, prepare_run  # noqa: E402


def _load_grid(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _unique_prompt_ids(grid: dict) -> list[str]:
    seen: list[str] = []
    for row in grid.get("rows") or []:
        pid = row["prompt_id"]
        if pid not in seen:
            seen.append(pid)
    return seen


def stage_from_bank(grid: dict, bank: Path, out: Path) -> dict:
    """Partial staging: one image per prompt_id when a bank success exists."""
    out.mkdir(parents=True, exist_ok=True)
    by_pid: dict[str, Path] = {}
    for p in (bank / "successes").rglob("*.png"):
        if "identity" in p.name:
            continue
        # color_val_12_s0_A_d0.5_k1.png
        name = p.name
        parts = name.split("_s")
        if len(parts) < 2:
            continue
        pid = parts[0].replace("color_val_", "color_val:").replace("shape_val_", "shape_val:").replace(
            "texture_val_", "texture_val:"
        )
        # fix only first underscore after category_split
        for cat in ("color", "shape", "texture"):
            for sp in ("val", "train"):
                pref = f"{cat}_{sp}_"
                if name.startswith(pref):
                    rest = name[len(pref) :].split("_s")[0]
                    pid = f"{cat}_{sp}:{rest}"
                    break
        by_pid.setdefault(pid, p)

    staged = []
    missing = []
    for row in grid["rows"]:
        pid = row["prompt_id"]
        img = by_pid.get(pid)
        if img is None:
            missing.append(pid)
            continue
        staged.append(
            {
                "prompt_id": pid,
                "seed_index": row["seed_index"],
                "noise_seed": row["noise_seed"],
                "category": row["category"],
                "text": row["text"],
                "image": str(img.relative_to(ROOT)) if img.is_relative_to(ROOT) else str(img),
                "note": "reused_bank_success_not_seed_matched",
            }
        )

    report = {
        "schema": "equal-cat-clearfeat-stage-from-bank-v1",
        "ts": datetime.now(timezone.utc).isoformat(),
        "not_equal_cat_blip": True,
        "clears_random_0_6135": False,
        "n_grid": len(grid["rows"]),
        "n_staged_rows": len(staged),
        "n_missing_prompt_ids": len(set(missing)),
        "unique_prompt_ids": _unique_prompt_ids(grid),
        "missing_prompt_ids_sample": sorted(set(missing))[:20],
        "staged_sample": staged[:5],
    }
    (out / "stage_from_bank.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def run_campaign_decode(prompt_ids: list[str], out: Path, *, n: int, shortlist: int, device: str, blip_device: str) -> None:
    """Run Idea A BoN for most ids; Idea B+overlay for known hard Equal-cat ids."""
    out.mkdir(parents=True, exist_ok=True)
    overlay = ROOT / "artifacts/reports/massive_clear_feat_5k_2026-12-03/configs/attribute_slots_overlay.json"
    hard_b = {"shape_val:181", "shape_val:297", "texture_val:30"}
    idea_a = [p for p in prompt_ids if p not in hard_b]
    idea_b = [p for p in prompt_ids if p in hard_b]
    cmds = []
    py = str(ROOT / ".venv/bin/python")
    base = [
        py, "-u", str(ROOT / "src/massive_clear_feat_campaign.py"),
        "--split", "val", "--streams", "12", "--n", str(n), "--shortlist", str(shortlist),
        "--blip-device", blip_device, "--device", device, "--target-successes", "9999",
    ]
    if idea_a:
        cmds.append(base + ["--idea", "A", "--prompt-ids", ",".join(idea_a), "--out", str(out / "campaign")])
    if idea_b and overlay.is_file():
        cmds.append(
            base
            + [
                "--idea", "B", "--overlay-json", str(overlay),
                "--prompt-ids", ",".join(idea_b),
                "--out", str(out / "campaign_ideab"),
            ]
        )
    (out / "decode_command.json").write_text(
        json.dumps({"cmds": cmds, "hard_idea_b": sorted(idea_b), "ts": datetime.now(timezone.utc).isoformat()}, indent=2)
        + "\n"
    )
    for cmd in cmds:
        subprocess.check_call(cmd, cwd=str(ROOT))
    # Merge Idea B ledger into campaign/ for adapter staging.
    camp = out / "campaign"
    camp.mkdir(parents=True, exist_ok=True)
    led = camp / "ledger.jsonl"
    b_led = out / "campaign_ideab" / "ledger.jsonl"
    if b_led.is_file():
        with led.open("a", encoding="utf-8") as fo, b_led.open(encoding="utf-8") as fi:
            fo.write(fi.read())


def stage_adapter_from_campaign(grid: dict, campaign_out: Path, out: Path, method: str = "clearfeat_bon") -> dict:
    """Map campaign ledger rows (stream≈seed_index) into prepare_run layouts."""
    ledger = campaign_out / "ledger.jsonl"
    by_key: dict[tuple[str, int], dict] = {}
    if ledger.is_file():
        for line in ledger.read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            # attempt_key A|pid|streamN|N32
            stream = int(r.get("stream", 0))
            by_key[(r["prompt_id"], stream)] = r

    per_cat: dict[str, list[ImageEntry]] = defaultdict(list)
    missing = []
    for row in grid["rows"]:
        pid = row["prompt_id"]
        si = int(row["seed_index"])
        rec = by_key.get((pid, si))
        img = None
        if rec and rec.get("best_image_path"):
            cand = ROOT / rec["best_image_path"]
            if cand.is_file():
                img = cand
        if img is None:
            missing.append({"prompt_id": pid, "seed_index": si})
            continue
        per_cat[row["category"]].append(
            ImageEntry(
                prompt_id=pid,
                prompt=row["text"],
                seed=str(row["noise_seed"]),
                image_id=f"{pid}|{row['noise_seed']}|{method}",
                image_path=str(img.resolve()),
                method=method,
                category=row["category"],
                group_id=pid,
            )
        )

    manifests = {}
    source_root = ROOT / "data/external/T2I-CompBench"
    for cat, entries in per_cat.items():
        if len(entries) != 60:
            # still stage what we have under a diagnostic folder; prepare_run wants consistent runs
            diag = out / f"partial_{cat}_{method}"
            diag.mkdir(parents=True, exist_ok=True)
            (diag / "entries.json").write_text(
                json.dumps([e.__dict__ for e in entries], indent=2, default=str) + "\n"
            )
            manifests[cat] = {"partial": True, "n": len(entries), "dir": str(diag)}
            continue
        run_dir = (out / f"adapter_{cat}_{method}").resolve()
        if run_dir.exists():
            shutil.rmtree(run_dir)
        manifests[cat] = prepare_run(entries, run_dir, source_root)

    summary = {
        "schema": "equal-cat-clearfeat-adapter-stage-v1",
        "ts": datetime.now(timezone.utc).isoformat(),
        "not_equal_cat_blip": True,
        "clears_random_0_6135": False,
        "method": method,
        "n_missing": len(missing),
        "missing_sample": missing[:20],
        "manifests": {k: (v if isinstance(v, dict) and v.get("partial") else {"out_dir": str(v.get("out_dir", ""))}) for k, v in manifests.items()},
    }
    (out / "adapter_stage_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def write_report(out: Path, *, stage_bank: dict | None, adapter: dict | None, n: int, shortlist: int) -> None:
    lines = [
        "# Equal-cat clear-feat decode REPORT",
        "",
        f"Updated: `{datetime.now(timezone.utc).isoformat()}`",
        "",
        "**Fence:** `not_equal_cat_blip`. Do **not** claim sealed Equal-cat > 0.6135 until official CUDA BLIP-VQA mean is in.",
        "",
        f"- BoN settings: N={n}, shortlist={shortlist}, idea=A, streams=12 (seed_index).",
        "- Protocol deviation: clear-feat BoN ≠ joint ReNO 50-pt teacher.",
        "",
    ]
    if stage_bank:
        lines += [
            "## Stage-from-bank (partial)",
            f"- staged_rows={stage_bank.get('n_staged_rows')} / grid={stage_bank.get('n_grid')}",
            f"- missing prompt_ids≈{stage_bank.get('n_missing_prompt_ids')}",
            "",
        ]
    if adapter:
        lines += [
            "## Adapter staging",
            f"- missing seed rows={adapter.get('n_missing')}",
            f"- manifests={list((adapter.get('manifests') or {}).keys())}",
            "",
        ]
    lines += [
        "## Next (CUDA)",
        "```bash",
        ".venv-tto/bin/python src/equal_cat_blip_vqa_followon.py --print-score-command",
        "# Replace <OUT> with each absolute adapter_color_* / adapter_shape_* / adapter_texture_* dir.",
        "```",
        "",
    ]
    (out / "REPORT.md").write_text("\n".join(lines) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed-grid", type=Path, default=ROOT / "artifacts/equal_cat_blip_vqa_followon/seed_grid.json")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n", type=int, default=32)
    ap.add_argument("--shortlist", type=int, default=8)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--blip-device", default="cpu")
    ap.add_argument("--stage-from-bank", action="store_true")
    ap.add_argument("--bank", type=Path, default=ROOT / "artifacts/reports/massive_clear_feat_5k_2026-12-03")
    ap.add_argument("--skip-campaign", action="store_true", help="only stage from existing campaign/ out")
    ap.add_argument("--not-equal-cat-until-official-score", action="store_true", default=True)
    args = ap.parse_args()

    out = args.out if args.out.is_absolute() else (ROOT / args.out)
    out.mkdir(parents=True, exist_ok=True)
    grid = _load_grid(args.seed_grid)
    pids = _unique_prompt_ids(grid)
    (out / "prompt_ids.json").write_text(json.dumps({"n": len(pids), "prompt_ids": pids}, indent=2) + "\n")

    stage_bank = None
    if args.stage_from_bank:
        stage_bank = stage_from_bank(grid, args.bank, out)

    adapter = None
    if not args.skip_campaign and not args.stage_from_bank:
        run_campaign_decode(pids, out, n=args.n, shortlist=args.shortlist, device=args.device, blip_device=args.blip_device)
        adapter = stage_adapter_from_campaign(grid, out / "campaign", out)
    elif args.skip_campaign and (out / "campaign" / "ledger.jsonl").is_file():
        adapter = stage_adapter_from_campaign(grid, out / "campaign", out)

    write_report(out, stage_bank=stage_bank, adapter=adapter, n=args.n, shortlist=args.shortlist)
    fence = {
        "schema": "equal-cat-clearfeat-fence-v1",
        "not_equal_cat_blip": True,
        "clears_random_0_6135": False,
        "ran_vqa": False,
        "protocol": "clearfeat_bon_streams12",
        "teacher_joint_reno": False,
    }
    (out / "FENCE.json").write_text(json.dumps(fence, indent=2) + "\n")
    print(json.dumps({"out": str(out), "prompt_ids": len(pids), "stage_bank": bool(stage_bank), "adapter": bool(adapter)}, indent=2))


if __name__ == "__main__":
    main()
