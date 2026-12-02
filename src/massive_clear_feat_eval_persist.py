#!/usr/bin/env python3
"""Fail-closed persistence eval for massive clear-feat campaign (ledger + successes/).

Scores are BLIP slot-product rerank deltas — **not** Equal-cat BLIP-VQA.
Every report field carries not_equal_cat_blip: true.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REPORT_DIR = ROOT / "artifacts/reports/massive_clear_feat_5k_2026-12-03"
DEFAULT_LEDGER = DEFAULT_REPORT_DIR / "ledger.jsonl"
DEFAULT_OUT_DIR = DEFAULT_REPORT_DIR / "eval"
REPORT_SCHEMA = "massive-clear-feat-persistence-eval-v1"
LEDGER_SCHEMA = "massive-clear-feat-ledger-v1"
MIN_VAL_ATTEMPTS_PERSISTENCE = 30
MIN_TRAIN_ATTEMPTS_COMPARE = 30
BOOTSTRAP_DRAWS = 2000
BOOTSTRAP_SEED = 20261203
BOOTSTRAP_MIN_N = 30
MAJOR_DELTA_THRESHOLD = 0.20
# Mirrors plan "expand if success rate ≥15% on train" — val floor for persistence claim.
MIN_VAL_SUCCESS_RATE_FLOOR = 0.15
MIN_VAL_MAJORS_ABSOLUTE = 3
TRAIN_VAL_MAJOR_RATIO_FLOOR = 0.25


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def load_ledger(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.is_file():
        raise FileNotFoundError(path)
    for line_no, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = raw.strip()
        if not line:
            continue
        row = json.loads(line)
        if row.get("schema") != LEDGER_SCHEMA:
            raise ValueError(f"{path}:{line_no}: expected schema {LEDGER_SCHEMA!r}")
        rows.append(row)
    return rows


def bernoulli_bootstrap_ci(flags: np.ndarray, *, draws: int, seed: int) -> dict[str, Any] | None:
    n = int(flags.size)
    if n < BOOTSTRAP_MIN_N:
        return None
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(draws, n))
    samples = flags[idx].mean(axis=1)
    lo, hi = np.quantile(samples, [0.025, 0.975]).tolist()
    return {
        "n": n,
        "point_estimate": float(flags.mean()),
        "ci_95": [float(lo), float(hi)],
        "draws": draws,
        "seed": seed,
        "method": "iid_bernoulli_resample",
        "numpy_version": np.__version__,
    }


def split_stats(rows: list[dict[str, Any]], split: str) -> dict[str, Any]:
    sub = [r for r in rows if r.get("split") == split]
    successes = sum(1 for r in sub if r.get("success"))
    majors = sum(1 for r in sub if r.get("major_improvement"))
    attempts = len(sub)
    success_flags = np.array([1.0 if r.get("success") else 0.0 for r in sub], dtype=np.float64)
    major_flags = np.array(
        [1.0 if r.get("major_improvement") else 0.0 for r in sub], dtype=np.float64
    )
    deltas = [
        float(r["delta_blip_vs_identity"])
        for r in sub
        if isinstance(r.get("delta_blip_vs_identity"), (int, float))
    ]
    by_cat: dict[str, dict[str, int]] = defaultdict(lambda: {"attempts": 0, "successes": 0, "majors": 0})
    for r in sub:
        cat = str(r.get("category", "unknown"))
        by_cat[cat]["attempts"] += 1
        if r.get("success"):
            by_cat[cat]["successes"] += 1
        if r.get("major_improvement"):
            by_cat[cat]["majors"] += 1

    return {
        "split": split,
        "attempts": attempts,
        "successes": successes,
        "majors": majors,
        "success_rate": (successes / attempts) if attempts else None,
        "major_rate": (majors / attempts) if attempts else None,
        "major_among_successes_rate": (majors / successes) if successes else None,
        "delta_blip_vs_identity": {
            "mean": float(np.mean(deltas)) if deltas else None,
            "median": float(np.median(deltas)) if deltas else None,
            "n": len(deltas),
        },
        "bootstrap_success_rate": bernoulli_bootstrap_ci(
            success_flags, draws=BOOTSTRAP_DRAWS, seed=BOOTSTRAP_SEED + hash(split) % 10_000
        ),
        "bootstrap_major_rate": bernoulli_bootstrap_ci(
            major_flags, draws=BOOTSTRAP_DRAWS, seed=BOOTSTRAP_SEED + 17_000 + hash(split) % 10_000
        ),
        "by_category": dict(sorted(by_cat.items())),
    }


def audit_success_artifacts(rows: list[dict[str, Any]], report_dir: Path) -> dict[str, Any]:
    missing: list[str] = []
    checked = 0
    for r in rows:
        if not r.get("success"):
            continue
        checked += 1
        for key in ("success_image_path",):
            rel = r.get(key)
            if not rel:
                missing.append(f"{r.get('attempt_key')}:missing_{key}")
                continue
            p = (ROOT / rel) if not Path(rel).is_absolute() else Path(rel)
            if not p.is_file():
                missing.append(str(rel))
    extra_on_disk = 0
    successes_root = report_dir / "successes"
    if successes_root.is_dir():
        for p in successes_root.rglob("*.png"):
            if p.name.endswith("_identity.png"):
                continue
            extra_on_disk += 1
    return {
        "ledger_success_rows": checked,
        "missing_success_files": missing,
        "png_under_successes_excl_identity": extra_on_disk,
        "artifact_ok": len(missing) == 0,
    }


def evaluate_persistence(
    train: dict[str, Any],
    val: dict[str, Any],
    *,
    claim: bool,
) -> dict[str, Any]:
    val_attempts = val["attempts"] or 0
    train_attempts = train["attempts"] or 0
    permitted = val_attempts >= MIN_VAL_ATTEMPTS_PERSISTENCE

    gates: list[dict[str, Any]] = [
        {
            "id": "G1_min_val_attempts",
            "required": MIN_VAL_ATTEMPTS_PERSISTENCE,
            "observed": val_attempts,
            "pass": permitted,
        },
        {
            "id": "G2_not_equal_cat_disclosure",
            "pass": True,
            "note": "Report uses BLIP-rr only; not Equal-cat BLIP-VQA.",
        },
        {
            "id": "G3_min_val_majors",
            "required": MIN_VAL_MAJORS_ABSOLUTE,
            "observed": val["majors"],
            "pass": (val["majors"] or 0) >= MIN_VAL_MAJORS_ABSOLUTE,
        },
        {
            "id": "G4_val_success_rate_floor",
            "required": MIN_VAL_SUCCESS_RATE_FLOOR,
            "observed": val["success_rate"],
            "pass": val["success_rate"] is not None and val["success_rate"] >= MIN_VAL_SUCCESS_RATE_FLOOR,
        },
    ]

    train_major_rate = train["major_rate"]
    val_major_rate = val["major_rate"]
    ratio_ok = False
    if (
        train_attempts >= MIN_TRAIN_ATTEMPTS_COMPARE
        and train_major_rate is not None
        and val_major_rate is not None
        and train_major_rate > 0
    ):
        ratio_ok = val_major_rate >= TRAIN_VAL_MAJOR_RATIO_FLOOR * train_major_rate
    elif val_major_rate is not None and val_attempts >= MIN_VAL_ATTEMPTS_PERSISTENCE:
        ratio_ok = val_major_rate >= MIN_VAL_SUCCESS_RATE_FLOOR * 0.5

    gates.append(
        {
            "id": "G5_val_major_rate_vs_train",
            "train_major_rate": train_major_rate,
            "val_major_rate": val_major_rate,
            "ratio_floor": TRAIN_VAL_MAJOR_RATIO_FLOOR,
            "pass": ratio_ok if permitted else False,
            "skipped_compare": train_attempts < MIN_TRAIN_ATTEMPTS_COMPARE,
        }
    )

    bootstrap_major = val.get("bootstrap_major_rate")
    ci_lower_positive = False
    if bootstrap_major and bootstrap_major.get("ci_95"):
        ci_lower_positive = bootstrap_major["ci_95"][0] > 0.0
    gates.append(
        {
            "id": "G6_val_major_bootstrap_ci_lb_gt_0",
            "pass": ci_lower_positive if permitted and bootstrap_major else False,
            "ci_95": bootstrap_major.get("ci_95") if bootstrap_major else None,
            "skipped_bootstrap": bootstrap_major is None,
        }
    )

    all_core = all(g["pass"] for g in gates if g["id"] in {"G1_min_val_attempts", "G3_min_val_majors", "G4_val_success_rate_floor"})
    supported = permitted and all_core and (ratio_ok or ci_lower_positive)

    verdict = "insufficient_val_data"
    if permitted:
        verdict = "supported" if supported else "not_demonstrated"

    out: dict[str, Any] = {
        "persistence_claim_permitted": permitted,
        "persistence_supported": supported,
        "verdict": verdict,
        "gates": gates,
        "fail_closed": not permitted,
        "claim_requested": claim,
    }

    if claim and not permitted:
        out["error"] = (
            f"FAIL CLOSED: --claim-persistence requires val_attempts>={MIN_VAL_ATTEMPTS_PERSISTENCE} "
            f"(observed {val_attempts})."
        )
    elif claim and not supported:
        out["error"] = "FAIL CLOSED: persistence gates not satisfied (see gates)."

    return out


def render_md(report: dict[str, Any]) -> str:
    train = report["splits"]["train"]
    val = report["splits"]["val"]
    pers = report["persistence"]
    lines = [
        "# Massive clear-feat — val persistence eval",
        "",
        f"Updated: {report['generated_at']}",
        f"Schema: `{report['schema']}`",
        "",
        "## Metric honesty",
        "",
        "- **not_equal_cat_blip: true** — BLIP slot-product rerank only.",
        "- **Does not** measure or claim Equal-cat BLIP-VQA or comparison to random **0.6135**.",
        "",
        "## Ledger counts",
        "",
        f"| split | attempts | successes | majors (Δ≥{MAJOR_DELTA_THRESHOLD}) | success rate | major rate |",
        "|-------|----------|-----------|-----------------------------------|--------------|------------|",
        f"| train | {train['attempts']} | {train['successes']} | {train['majors']} | "
        f"{_fmt_rate(train['success_rate'])} | {_fmt_rate(train['major_rate'])} |",
        f"| val | {val['attempts']} | {val['successes']} | {val['majors']} | "
        f"{_fmt_rate(val['success_rate'])} | {_fmt_rate(val['major_rate'])} |",
        "",
        "## Persistence verdict",
        "",
        f"- **verdict:** `{pers['verdict']}`",
        f"- **claim permitted (val_attempts≥{MIN_VAL_ATTEMPTS_PERSISTENCE}):** {pers['persistence_claim_permitted']}",
        f"- **supported:** {pers['persistence_supported']}",
        "",
        "### Gates",
        "",
    ]
    for g in pers["gates"]:
        lines.append(f"- **{g['id']}:** pass={g['pass']}")
    if pers.get("error"):
        lines.append("")
        lines.append(f"**{pers['error']}**")
    lines.extend(
        [
            "",
            "## Artifacts",
            "",
            f"- artifact_ok: {report['artifacts']['artifact_ok']}",
            f"- missing files: {len(report['artifacts']['missing_success_files'])}",
            "",
            "Regenerate: `python src/massive_clear_feat_eval_persist.py`",
        ]
    )
    return "\n".join(lines) + "\n"


def _fmt_rate(x: float | None) -> str:
    if x is None:
        return "—"
    return f"{x:.4f}"


def build_report(
    rows: list[dict[str, Any]],
    report_dir: Path,
    *,
    claim: bool,
) -> dict[str, Any]:
    other_splits = sorted({str(r.get("split")) for r in rows} - {"train", "val"})
    train = split_stats(rows, "train")
    val = split_stats(rows, "val")
    persistence = evaluate_persistence(train, val, claim=claim)
    artifacts = audit_success_artifacts(rows, report_dir)

    not_equal = all(r.get("not_equal_cat_blip") is True for r in rows) if rows else True

    return {
        "schema": REPORT_SCHEMA,
        "generated_at": utc_now(),
        "not_equal_cat_blip": True,
        "equal_cat_blip_claimed": False,
        "ledger_schema": LEDGER_SCHEMA,
        "ledger_path": str(report_dir / "ledger.jsonl"),
        "n_ledger_rows": len(rows),
        "splits": {"train": train, "val": val, "other_split_counts": _other_split_counts(rows, other_splits)},
        "persistence": persistence,
        "artifacts": artifacts,
        "constants": {
            "MIN_VAL_ATTEMPTS_PERSISTENCE": MIN_VAL_ATTEMPTS_PERSISTENCE,
            "MAJOR_DELTA_THRESHOLD": MAJOR_DELTA_THRESHOLD,
            "BOOTSTRAP_MIN_N": BOOTSTRAP_MIN_N,
            "BOOTSTRAP_DRAWS": BOOTSTRAP_DRAWS,
        },
        "integrity": {
            "all_rows_not_equal_cat_blip": not_equal,
        },
    }


def _other_split_counts(rows: list[dict[str, Any]], splits: list[str]) -> dict[str, int]:
    out: dict[str, int] = {}
    for sp in splits:
        out[sp] = sum(1 for r in rows if r.get("split") == sp)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="Val persistence eval for massive clear-feat ledger.")
    ap.add_argument("--report-dir", type=Path, default=DEFAULT_REPORT_DIR)
    ap.add_argument("--ledger", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument(
        "--claim-persistence",
        action="store_true",
        help="Exit 1 unless val_attempts>=30 and persistence gates pass (fail closed).",
    )
    args = ap.parse_args()

    report_dir = args.report_dir.resolve()
    ledger = (args.ledger or report_dir / "ledger.jsonl").resolve()
    out_dir = (args.out_dir or report_dir / "eval").resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = load_ledger(ledger)
    report = build_report(rows, report_dir, claim=args.claim_persistence)

    json_path = out_dir / "persistence_report.json"
    md_path = out_dir / "persistence_report.md"
    json_path.write_text(json.dumps(report, indent=2, sort_keys=False) + "\n", encoding="utf-8")
    md_path.write_text(render_md(report), encoding="utf-8")

    print(json.dumps({"written": [str(json_path), str(md_path)], "verdict": report["persistence"]["verdict"]}))

    if args.claim_persistence and report["persistence"].get("error"):
        print(report["persistence"]["error"], file=sys.stderr)
        return 1
    if not report["integrity"]["all_rows_not_equal_cat_blip"]:
        print("FAIL CLOSED: ledger row missing not_equal_cat_blip:true", file=sys.stderr)
        return 1
    if report["artifacts"]["missing_success_files"]:
        print("WARN: success rows missing image files (see persistence_report.json)", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())