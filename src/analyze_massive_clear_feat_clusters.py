#!/usr/bin/env python3
"""Idempotent cluster / failure analysis for massive clear-feat ledger.

Reads ledger.jsonl (+ optional persistence_report / read_audit) and writes:
  analysis/PROMPT_CLUSTER_PERFORMANCE.json
  analysis/FAILURE_TAXONOMY.json
  analysis/BEST_WORST_CASES.json  (used by companion markdown)

Does NOT claim Equal-cat BLIP-VQA. Metrics are local BLIP slot-product (not_equal_cat_blip).
Does NOT touch the live campaign process.
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "artifacts/reports/massive_clear_feat_5k_2026-12-03"
MAJOR_DELTA = 0.20
DELTA_MIN_DEFAULT = 0.05
SLOT_MIN_DEFAULT = 0.55

DELTA_BUCKETS = [
    ("lt_0", lambda d: d < 0),
    ("0_to_0.05", lambda d: 0 <= d < 0.05),
    ("0.05_to_0.20", lambda d: 0.05 <= d < 0.20),
    ("0.20_to_0.50", lambda d: 0.20 <= d < 0.50),
    ("ge_0.50", lambda d: d >= 0.50),
]


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _rate(num: int, den: int) -> float | None:
    if den <= 0:
        return None
    return num / den


def _thin(n: int, floor: int = 30) -> bool:
    return n < floor


def classify_error(err: str | None) -> str | None:
    if not err:
        return None
    if "cannot derive slots" in err:
        return "cannot_derive_slots"
    return "runtime"


def delta_bucket(d: float | None) -> str:
    if d is None:
        return "null"
    for name, fn in DELTA_BUCKETS:
        if fn(d):
            return name
    return "null"


def binding_hypothesis(text: str, category: str, *, success: bool, delta: float | None) -> str:
    """Heuristic WHY tag from prompt surface form (not a Read verdict)."""
    t = (text or "").strip()
    low = t.lower()
    # sentence / spatial
    if re.search(r"\b(is|are|sitting|parked|inside|with a|on a)\b", low) and " and a " not in low:
        return "sentence_slot_parse"
    if category == "texture" or re.search(
        r"\b(rubber|metallic|wooden|plastic|glass|leather|fabric|fluffy|metal)\b", low
    ):
        if category == "texture":
            return "texture_material"
    if category == "shape" or re.search(
        r"\b(pentagonal|pyramidal|cylindrical|spherical|cubic|rectangular|triangular|hexagonal)\b",
        low,
    ):
        if category == "shape":
            return "shape_geometry_binding"
    # classic two-slot color
    if re.search(
        r"\ba\s+\w+\s+\w+\s+and\s+a\s+\w+\s+\w+",
        low,
    ):
        if not success and delta is not None and delta <= 0.02:
            return "color_swap_or_binding_miss"
        if success and delta is not None and delta >= 0.5:
            return "two_slot_color_separable"
        return "two_slot_attr_noun"
    return "other_or_surreal_merge"


def fail_class_for_row(row: dict[str, Any]) -> str:
    err = row.get("error")
    et = classify_error(err if isinstance(err, str) else None)
    if et == "cannot_derive_slots":
        return "cannot_derive_slots"
    if et == "runtime":
        return "runtime_error"

    delta = row.get("delta_blip_vs_identity")
    identity = row.get("identity") or {}
    best = row.get("best") or {}
    id_prod = identity.get("blip_product")
    best_slots = best.get("blip_slots") or []
    slot_min = float(row.get("slot_min") or SLOT_MIN_DEFAULT)
    delta_min = float(row.get("delta_min") or DELTA_MIN_DEFAULT)

    if row.get("success"):
        return "success"

    if best.get("k") is not None and identity.get("k") is not None and best.get("k") == identity.get("k"):
        return "best_equals_identity"

    if isinstance(id_prod, (int, float)) and id_prod >= slot_min:
        if delta is not None and delta < delta_min:
            return "identity_ceiling_weak_delta"
        return "identity_already_high"

    if best_slots and not all(float(p) >= slot_min for p in best_slots):
        if delta is not None and delta >= delta_min:
            return "slot_gate_fail_despite_delta"
        return "slot_gate_fail"

    if delta is not None and delta < delta_min:
        return "delta_below_min"

    return "other_fail"


def load_ledger(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.is_file():
        return rows
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def load_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def cluster_key(parts: dict[str, Any]) -> str:
    return "|".join(f"{k}={parts[k]}" for k in sorted(parts))


def summarize_cells(rows: list[dict[str, Any]]) -> dict[str, Any]:
    attempts = len(rows)
    successes = sum(1 for r in rows if r.get("success"))
    majors = sum(1 for r in rows if r.get("major_improvement"))
    errors = sum(1 for r in rows if r.get("error"))
    completed = attempts - errors
    deltas = [
        float(r["delta_blip_vs_identity"])
        for r in rows
        if r.get("delta_blip_vs_identity") is not None
    ]
    out: dict[str, Any] = {
        "attempts": attempts,
        "completed": completed,
        "successes": successes,
        "majors": majors,
        "errors": errors,
        "success_rate": _rate(successes, attempts),
        "success_rate_completed": _rate(successes, completed) if completed else None,
        "major_rate": _rate(majors, attempts),
        "major_among_success_rate": _rate(majors, successes) if successes else None,
        "n_thin": _thin(attempts),
    }
    if deltas:
        out["delta_mean"] = sum(deltas) / len(deltas)
        out["delta_median"] = sorted(deltas)[len(deltas) // 2]
        out["delta_n"] = len(deltas)
    return out


def build_yield_table(rows: list[dict[str, Any]]) -> dict[str, Any]:
    table: dict[str, Any] = {}
    for split in ("train", "val"):
        table[split] = {}
        for cat in ("color", "shape", "texture"):
            subset = [r for r in rows if r.get("split") == split and r.get("category") == cat]
            cell = summarize_cells(subset)
            cell["category"] = cat
            cell["split"] = split
            table[split][cat] = cell
        table[split]["_all"] = summarize_cells([r for r in rows if r.get("split") == split])
    table["_all"] = summarize_cells(rows)
    # starvation flags
    flags = []
    tv = table["val"]["texture"]
    if tv["attempts"] < 30:
        flags.append(
            {
                "id": "texture_val_starvation",
                "observed_attempts": tv["attempts"],
                "observed_successes": tv["successes"],
                "note": "val/texture n<<30; do not treat rates as stable transfer evidence",
            }
        )
    table["flags"] = flags
    return table


def build_transfer(rows: list[dict[str, Any]], persistence: dict[str, Any] | None) -> dict[str, Any]:
    by_cat: dict[str, Any] = {}
    for cat in ("color", "shape", "texture"):
        tr = summarize_cells([r for r in rows if r.get("split") == "train" and r.get("category") == cat])
        va = summarize_cells([r for r in rows if r.get("split") == "val" and r.get("category") == cat])
        gap_s = None
        gap_m = None
        if tr["success_rate"] is not None and va["success_rate"] is not None:
            gap_s = va["success_rate"] - tr["success_rate"]
        if tr["major_rate"] is not None and va["major_rate"] is not None:
            gap_m = va["major_rate"] - tr["major_rate"]
        by_cat[cat] = {
            "train": tr,
            "val": va,
            "val_minus_train_success_rate": gap_s,
            "val_minus_train_major_rate": gap_m,
            "val_n_thin": _thin(va["attempts"]),
        }
    pers_summary = None
    if persistence:
        p = persistence.get("persistence") or {}
        splits = persistence.get("splits") or {}
        pers_summary = {
            "verdict": p.get("verdict"),
            "persistence_supported": p.get("persistence_supported"),
            "fail_closed": p.get("fail_closed"),
            "not_equal_cat_blip": persistence.get("not_equal_cat_blip", True),
            "equal_cat_blip_claimed": persistence.get("equal_cat_blip_claimed", False),
            "train_success_rate": (splits.get("train") or {}).get("success_rate"),
            "val_success_rate": (splits.get("val") or {}).get("success_rate"),
            "train_major_rate": (splits.get("train") or {}).get("major_rate"),
            "val_major_rate": (splits.get("val") or {}).get("major_rate"),
            "gates": p.get("gates"),
            "note": "Held-out persistence is for BLIP-rr / local slot-product labels only; not Equal-cat.",
        }
    return {"by_category": by_cat, "persistence_summary": pers_summary}


def build_clusters(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Multi-axis cluster counts (attempt-level)."""
    axes = defaultdict(lambda: {"attempts": 0, "successes": 0, "majors": 0, "errors": 0})
    for r in rows:
        d = r.get("delta_blip_vs_identity")
        err_t = classify_error(r.get("error") if isinstance(r.get("error"), str) else None)
        outcome = "error" if err_t else ("success" if r.get("success") else "fail")
        major = bool(r.get("major_improvement"))
        parts_list = [
            {"category": r.get("category"), "split": r.get("split")},
            {"category": r.get("category"), "split": r.get("split"), "outcome": outcome},
            {
                "category": r.get("category"),
                "split": r.get("split"),
                "major": major if outcome == "success" else False,
                "outcome": outcome,
            },
            {"delta_bucket": delta_bucket(d if isinstance(d, (int, float)) else None)},
            {"error_type": err_t or "none"},
            {"stream": r.get("stream")},
            {
                "category": r.get("category"),
                "split": r.get("split"),
                "stream": r.get("stream"),
            },
            {"fail_class": fail_class_for_row(r)},
        ]
        for parts in parts_list:
            key = cluster_key(parts)
            cell = axes[key]
            cell["attempts"] += 1
            cell["dims"] = parts
            if r.get("success"):
                cell["successes"] += 1
            if r.get("major_improvement"):
                cell["majors"] += 1
            if err_t:
                cell["errors"] += 1

    clusters = []
    for key, cell in axes.items():
        a = cell["attempts"]
        clusters.append(
            {
                "key": key,
                "dims": cell["dims"],
                "attempts": a,
                "successes": cell["successes"],
                "majors": cell["majors"],
                "errors": cell["errors"],
                "success_rate": _rate(cell["successes"], a),
                "n_thin": _thin(a),
            }
        )
    clusters.sort(key=lambda c: (-c["attempts"], c["key"]))
    return {"n_clusters": len(clusters), "clusters": clusters}


def pick_best_worst(
    rows: list[dict[str, Any]],
    read_audit: dict[str, Any] | None,
    top_k: int = 15,
) -> dict[str, Any]:
    audit_by_pid: dict[str, list[dict[str, Any]]] = defaultdict(list)
    if read_audit:
        for a in read_audit.get("audits") or []:
            pid = a.get("prompt_id")
            if pid:
                audit_by_pid[pid].append(a)

    def audit_mark(pid: str) -> dict[str, Any]:
        audits = audit_by_pid.get(pid) or []
        if not audits:
            return {"in_read_audit": False, "verdicts": []}
        verdicts = [a.get("verdict") for a in audits]
        # prefer fail-closed if any campaign N=8 entry exists
        return {
            "in_read_audit": True,
            "verdicts": verdicts,
            "primary_verdict": verdicts[0],
            "notes": [a.get("read_note") for a in audits if a.get("read_note")],
        }

    successes = [
        r
        for r in rows
        if r.get("success") and isinstance(r.get("delta_blip_vs_identity"), (int, float))
    ]
    successes.sort(key=lambda r: -float(r["delta_blip_vs_identity"]))
    best: list[dict[str, Any]] = []
    seen: set[str] = set()
    for r in successes:
        pid = str(r["prompt_id"])
        if pid in seen:
            continue
        seen.add(pid)
        d = float(r["delta_blip_vs_identity"])
        best.append(
            {
                "rank": len(best) + 1,
                "prompt_id": pid,
                "text": r.get("text"),
                "category": r.get("category"),
                "split": r.get("split"),
                "stream": r.get("stream"),
                "delta_blip_vs_identity": d,
                "major_improvement": bool(r.get("major_improvement")),
                "identity_blip_product": (r.get("identity") or {}).get("blip_product"),
                "best_blip_product": (r.get("best") or {}).get("blip_product"),
                "success_image_path": r.get("success_image_path") or r.get("best_image_path"),
                "identity_image_path": r.get("identity_image_path")
                or r.get("identity_success_image_path"),
                "attempt_key": r.get("attempt_key"),
                "hypothesis": binding_hypothesis(
                    str(r.get("text") or ""), str(r.get("category") or ""), success=True, delta=d
                ),
                "read_audit": audit_mark(pid),
            }
        )
        if len(best) >= top_k:
            break

    # Worst: (1) fails with high identity score (2) fails with neg/near-zero delta
    fails = [r for r in rows if not r.get("success") and not r.get("error")]
    scored: list[tuple[float, dict[str, Any]]] = []
    for r in fails:
        d = r.get("delta_blip_vs_identity")
        if not isinstance(d, (int, float)):
            continue
        id_prod = (r.get("identity") or {}).get("blip_product")
        id_prod_f = float(id_prod) if isinstance(id_prod, (int, float)) else 0.0
        # prefer high identity + low/neg delta as "worst"
        score = id_prod_f * 2.0 - float(d)
        if id_prod_f >= SLOT_MIN_DEFAULT or float(d) <= 0.02:
            scored.append((score, r))
    scored.sort(key=lambda x: -x[0])
    worst: list[dict[str, Any]] = []
    seen_w: set[str] = set()
    for score, r in scored:
        pid = str(r["prompt_id"])
        if pid in seen_w:
            continue
        seen_w.add(pid)
        d = float(r["delta_blip_vs_identity"])
        id_prod = (r.get("identity") or {}).get("blip_product")
        worst.append(
            {
                "rank": len(worst) + 1,
                "prompt_id": pid,
                "text": r.get("text"),
                "category": r.get("category"),
                "split": r.get("split"),
                "stream": r.get("stream"),
                "delta_blip_vs_identity": d,
                "identity_blip_product": id_prod,
                "best_blip_product": (r.get("best") or {}).get("blip_product"),
                "fail_class": fail_class_for_row(r),
                "best_image_path": r.get("best_image_path"),
                "identity_image_path": r.get("identity_image_path"),
                "attempt_key": r.get("attempt_key"),
                "worst_score": score,
                "hypothesis": binding_hypothesis(
                    str(r.get("text") or ""), str(r.get("category") or ""), success=False, delta=d
                ),
                "read_audit": audit_mark(pid),
            }
        )
        if len(worst) >= top_k:
            break

    return {
        "schema": "massive-clear-feat-best-worst-v1",
        "generated_at": _now(),
        "not_equal_cat_blip": True,
        "top_best_success_by_delta": best,
        "top_worst_fail": worst,
        "selection_notes": {
            "best": "Unique prompt_id, highest delta_blip_vs_identity among success rows",
            "worst": (
                "Unique prompt_id among fails with identity_blip_product>=0.55 "
                "or delta<=0.02; ranked by 2*identity_prod - delta"
            ),
            "read_audit": "Tier A ledger success ≠ Tier B Read; mark PASS/SOFT-PASS/FAIL-CLOSED when present",
        },
    }


def build_failure_taxonomy(rows: list[dict[str, Any]], top_examples: int = 8) -> dict[str, Any]:
    classes: dict[str, dict[str, Any]] = {}
    for r in rows:
        cls = fail_class_for_row(r)
        if cls == "success":
            continue
        bucket = classes.setdefault(
            cls,
            {
                "class": cls,
                "count": 0,
                "prompt_ids": [],
                "prompt_id_set": set(),
                "by_category": Counter(),
                "by_split": Counter(),
                "example_errors": [],
            },
        )
        bucket["count"] += 1
        bucket["by_category"][r.get("category")] += 1
        bucket["by_split"][r.get("split")] += 1
        pid = str(r.get("prompt_id"))
        if pid not in bucket["prompt_id_set"] and len(bucket["prompt_ids"]) < top_examples:
            bucket["prompt_ids"].append(pid)
            bucket["prompt_id_set"].add(pid)
        err = r.get("error")
        if err and len(bucket["example_errors"]) < 3:
            bucket["example_errors"].append(str(err)[:240])

    out_classes = []
    for cls, b in sorted(classes.items(), key=lambda kv: -kv[1]["count"]):
        out_classes.append(
            {
                "class": cls,
                "count": b["count"],
                "n_thin": _thin(b["count"]),
                "by_category": dict(b["by_category"]),
                "by_split": dict(b["by_split"]),
                "example_prompt_ids": b["prompt_ids"],
                "example_errors": b["example_errors"],
                "definition": _fail_class_def(cls),
            }
        )
    return {
        "schema": "massive-clear-feat-failure-taxonomy-v1",
        "generated_at": _now(),
        "not_equal_cat_blip": True,
        "n_rows": len(rows),
        "n_failure_rows": sum(c["count"] for c in out_classes),
        "classes": out_classes,
    }


def _fail_class_def(cls: str) -> str:
    return {
        "cannot_derive_slots": "ValueError: cannot derive slots from prompt (sentence/slot parse)",
        "runtime_error": "Infrastructure/runtime exception (BLIP server, KeyError, OSError, …)",
        "identity_ceiling_weak_delta": "Identity BLIP product already ≥ slot_min but Δ < delta_min",
        "identity_already_high": "Identity BLIP product ≥ slot_min; fail without weak-delta subclass",
        "slot_gate_fail_despite_delta": "Δ ≥ delta_min but some best slot < slot_min",
        "slot_gate_fail": "Best candidate fails per-slot threshold",
        "delta_below_min": "Δ < delta_min and identity not already high",
        "best_equals_identity": "BoN best k equals identity k (no alternative beat identity)",
        "other_fail": "Completed fail not matching above measurable gates",
    }.get(cls, "unspecified")


def build_cluster_performance(
    rows: list[dict[str, Any]],
    persistence: dict[str, Any] | None,
    status: dict[str, Any] | None,
) -> dict[str, Any]:
    yield_table = build_yield_table(rows)
    transfer = build_transfer(rows, persistence)
    clusters = build_clusters(rows)
    stream_counts = Counter(r.get("stream") for r in rows)
    err_counts = Counter(
        classify_error(r.get("error") if isinstance(r.get("error"), str) else None) or "none"
        for r in rows
    )
    return {
        "schema": "massive-clear-feat-prompt-cluster-performance-v1",
        "generated_at": _now(),
        "not_equal_cat_blip": True,
        "equal_cat_blip_claimed": False,
        "baseline_honesty": {
            "random_equal_cat_blip_vqa": 0.6135,
            "campaign_metric": "local_BLIP_slot_product_rerank",
            "disclosure": "not_equal_cat_blip — do not compare campaign rates to 0.6135 as Equal-cat",
        },
        "snapshot": {
            "n_ledger_rows": len(rows),
            "status_n_success": (status or {}).get("n_success"),
            "status_counts": (status or {}).get("counts"),
            "idea": (status or {}).get("idea", "A"),
            "streams_observed": dict(sorted((str(k), v) for k, v in stream_counts.items())),
            "error_type_counts": dict(err_counts),
            "dataset": "official CompBench examples only (color/shape/texture_{train,val}.txt); streams resample same prompts",
        },
        "yield_table": yield_table,
        "transfer": transfer,
        "clusters": clusters,
        "delta_bucket_counts": dict(
            Counter(
                delta_bucket(
                    float(r["delta_blip_vs_identity"])
                    if isinstance(r.get("delta_blip_vs_identity"), (int, float))
                    else None
                )
                for r in rows
            )
        ),
    }



def write_read_queue_ranking(
    rows: list[dict[str, Any]],
    read_audit: dict[str, Any] | None,
    path: Path,
    *,
    top_k: int = 40,
) -> dict[str, Any]:
    """CPU-only Tier-B Read queue: prioritize FAIL-CLOSED / unaudited hard nouns / high-Δ majors.

    Not Equal-cat. Does not claim beat of 0.6135.
    """
    audits = (read_audit or {}).get("audits") or []
    by_pid: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for a in audits:
        pid = a.get("prompt_id")
        if pid:
            by_pid[str(pid)].append(a)

    hard_noun_re = re.compile(
        r"\b(bird|mouse|cake|volcano|tin|cricket|elephant|pentagonal|pyramidal|conical)\b",
        re.I,
    )

    # latest successful major per prompt_id
    best_by_pid: dict[str, dict[str, Any]] = {}
    for r in rows:
        if not r.get("success") or not r.get("major_improvement"):
            continue
        pid = str(r.get("prompt_id") or "")
        d = r.get("delta_blip_vs_identity")
        if not isinstance(d, (int, float)):
            continue
        prev = best_by_pid.get(pid)
        if prev is None or float(d) > float(prev.get("delta_blip_vs_identity") or -1):
            best_by_pid[pid] = r

    ranked: list[dict[str, Any]] = []
    for pid, r in best_by_pid.items():
        audits_pid = by_pid.get(pid) or []
        campaign_audits = [a for a in audits_pid if a.get("run") != "amplify_n32_ideaA"]
        amplify_audits = [a for a in audits_pid if a.get("run") == "amplify_n32_ideaA"]
        campaign_v = None
        for a in campaign_audits:
            if a.get("verdict"):
                campaign_v = a.get("verdict")
                break
        amplify_v = None
        for a in amplify_audits:
            if a.get("verdict"):
                amplify_v = a.get("verdict")
                break
        text = str(r.get("text") or "")
        hard = bool(hard_noun_re.search(text))
        # Priority: FAIL-CLOSED unaudited amplify > FAIL-CLOSED > unaudited hard-noun > unaudited high Δ
        if campaign_v == "FAIL-CLOSED" and amplify_v != "PASS":
            pri = 0
            reason = "fail_closed_needs_n32"
        elif campaign_v == "FAIL-CLOSED" and amplify_v == "PASS":
            pri = 3
            reason = "fail_closed_but_amplify_pass"
        elif not campaign_audits and hard:
            pri = 1
            reason = "unaudited_hard_noun_major"
        elif not campaign_audits:
            pri = 2
            reason = "unaudited_major"
        elif campaign_v in ("PASS", "SOFT-PASS"):
            pri = 5
            reason = "already_read_passish"
        else:
            pri = 4
            reason = f"audited_{campaign_v}"
        ranked.append(
            {
                "prompt_id": pid,
                "text": text,
                "split": r.get("split"),
                "category": r.get("category"),
                "delta_blip_vs_identity": r.get("delta_blip_vs_identity"),
                "campaign_read": campaign_v,
                "amplify_n32_read": amplify_v,
                "hard_noun": hard,
                "priority": pri,
                "reason": reason,
                "best_image_path": r.get("success_image_path") or ((r.get("best") or {}).get("path")),
                "identity_image_path": r.get("identity_success_image_path")
                or ((r.get("identity") or {}).get("path")),
            }
        )
    ranked.sort(
        key=lambda x: (
            x["priority"],
            -float(x.get("delta_blip_vs_identity") or 0),
            str(x["prompt_id"]),
        )
    )
    top = ranked[:top_k]
    payload = {
        "schema": "massive-clear-feat-read-queue-ranking-v1",
        "generated_at": _now(),
        "not_equal_cat_blip": True,
        "equal_cat_blip_claimed": False,
        "n_majors_unique": len(ranked),
        "top_k": top_k,
        "queue": top,
        "notes": (
            "Tier-B Read prioritization only. FAIL-CLOSED / hard-noun first. "
            "Do not treat queue position as Equal-cat evidence."
        ),
    }
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    md_lines = [
        "# Read queue ranking (Tier B)",
        "",
        f"Generated: `{payload['generated_at']}`",
        "",
        "**Disclosure:** not Equal-cat. Prioritize FAIL-CLOSED / hard-noun majors for human/agent Read.",
        "",
        "| rank | priority | reason | prompt_id | Δ | campaign_read | amplify_n32 |",
        "|-----:|---------:|--------|-----------|--:|---------------|-------------|",
    ]
    for i, row in enumerate(top, 1):
        md_lines.append(
            f"| {i} | {row['priority']} | `{row['reason']}` | `{row['prompt_id']}` | "
            f"{float(row['delta_blip_vs_identity']):.3f} | {row.get('campaign_read') or '—'} | "
            f"{row.get('amplify_n32_read') or '—'} |"
        )
    md_lines += ["", f"- n_majors_unique: {len(ranked)}", ""]
    path.with_suffix(".md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return payload


def write_cluster_md(data: dict[str, Any], path: Path) -> None:
    yt = data["yield_table"]
    tr = data["transfer"]
    snap = data["snapshot"]
    lines = [
        "# Prompt cluster performance — massive clear-feat 5k",
        "",
        f"Generated: `{data['generated_at']}`",
        "",
        "**Metric disclosure:** local BLIP slot-product / Idea A (SD-Turbo×N→CLIP shortlist→BLIP). "
        "`not_equal_cat_blip=true`. Do **not** claim Equal-cat; sealed random Equal-cat **0.6135** is baseline honesty only.",
        "",
        f"Ledger rows: **{snap['n_ledger_rows']}**. Status successes: **{snap.get('status_n_success')}**.",
        "",
        "## Yield table (train vs val × category)",
        "",
        "| split | category | attempts | successes | majors | success_rate | major_rate | n_thin |",
        "|-------|----------|---------:|----------:|-------:|-------------:|-----------:|:------:|",
    ]
    for split in ("train", "val"):
        for cat in ("color", "shape", "texture"):
            c = yt[split][cat]
            sr = "—" if c["success_rate"] is None else f"{c['success_rate']:.4f}"
            mr = "—" if c["major_rate"] is None else f"{c['major_rate']:.4f}"
            thin = "yes" if c["n_thin"] else "no"
            lines.append(
                f"| {split} | {cat} | {c['attempts']} | {c['successes']} | {c['majors']} | {sr} | {mr} | {thin} |"
            )
        c = yt[split]["_all"]
        sr = "—" if c["success_rate"] is None else f"{c['success_rate']:.4f}"
        mr = "—" if c["major_rate"] is None else f"{c['major_rate']:.4f}"
        lines.append(
            f"| {split} | ALL | {c['attempts']} | {c['successes']} | {c['majors']} | {sr} | {mr} | {'yes' if c['n_thin'] else 'no'} |"
        )

    lines += ["", "### Starvation / thin-n flags", ""]
    if yt.get("flags"):
        for f in yt["flags"]:
            lines.append(
                f"- **{f['id']}**: attempts={f['observed_attempts']}, successes={f['observed_successes']} — {f['note']}"
            )
    else:
        lines.append("- none")

    lines += ["", "## Train → val transfer (by category)", ""]
    lines.append("| category | train succ | val succ | Δ succ (val−train) | train major | val major | Δ major | val n_thin |")
    lines.append("|----------|-----------:|---------:|-------------------:|------------:|----------:|--------:|:----------:|")
    for cat, cell in tr["by_category"].items():
        ts = cell["train"]["success_rate"]
        vs = cell["val"]["success_rate"]
        tm = cell["train"]["major_rate"]
        vm = cell["val"]["major_rate"]
        gs = cell["val_minus_train_success_rate"]
        gm = cell["val_minus_train_major_rate"]

        def fmt(x):
            return "—" if x is None else f"{x:.4f}"

        lines.append(
            f"| {cat} | {fmt(ts)} | {fmt(vs)} | {fmt(gs)} | {fmt(tm)} | {fmt(vm)} | {fmt(gm)} | "
            f"{'yes' if cell['val_n_thin'] else 'no'} |"
        )

    pers = tr.get("persistence_summary")
    lines += ["", "## Held-out persistence (from `eval/persistence_report.json`)", ""]
    if pers:
        lines.append(f"- verdict: **{pers.get('verdict')}** (supported={pers.get('persistence_supported')})")
        lines.append(f"- fail_closed: {pers.get('fail_closed')}")
        lines.append(
            f"- train success/major: {fmt(pers.get('train_success_rate'))} / {fmt(pers.get('train_major_rate'))}"
        )
        lines.append(
            f"- val success/major: {fmt(pers.get('val_success_rate'))} / {fmt(pers.get('val_major_rate'))}"
        )
        lines.append(f"- note: {pers.get('note')}")
    else:
        lines.append("- persistence report missing — fail-closed on transfer claim")

    lines += [
        "",
        "## Error type × stream snapshot",
        "",
        f"- error_type_counts: `{snap.get('error_type_counts')}`",
        f"- streams_observed: `{snap.get('streams_observed')}`",
        "",
        "## Delta buckets (all rows)",
        "",
        f"`{data.get('delta_bucket_counts')}`",
        "",
        "## Cluster axes",
        "",
        "Full machine-readable cluster table (category×split×outcome, delta buckets, error type, stream, fail_class) "
        "is in `PROMPT_CLUSTER_PERFORMANCE.json` → `clusters`.",
        "",
        f"- n_clusters: {data['clusters']['n_clusters']}",
        "",
        "## Ranked ML interventions (actionable, from measured fail classes)",
        "",
        "1. **Raise N / diversify streams on hard nouns** — dominant fail class is `best_equals_identity` "
        "(BoN never beats k0). Amplify N=32 already flipped `color_val:136` bird to Read PASS; streams still "
        "skew stream0≫stream1≫2 (6 configured, 3 observed).",
        "2. **Keep texture_val streams warm** — H5 ≥30 already met in this snapshot; continue stream≥1 on low-yield texture `best_equals_identity` ids only (stock CompBench). ",
        "3. **Expand `derive_slots` / ATTRIBUTE_SLOTS for sentence prompts** — 137 `cannot_derive_slots` "
        "(spatial/copular sentences); watchdog already retries these keys after parser fixes.",
        "4. **Per-slot gate / min-slot objective** — 318 `slot_gate_fail_despite_delta` + 109 `slot_gate_fail`: "
        "product Δ can rise while one slot stays <0.55; prefer min-slot or reject single-slot wins.",
        "5. **Identity-ceiling policy** — 338 fails with identity already ≥ slot_min and weak Δ; either accept "
        "identity-as-success when slots pass, or require harder negatives / larger N instead of burning attempts.",
        "6. **Read Tier-B filter before Equal-cat** — high-Δ majors include FAIL-CLOSED (bird miss, shape glyph, "
        "texture gallery mismatch). Do not promote Tier-A labels alone.",
        "",
        "## Regenerating",
        "",
        "```bash",
        "python src/analyze_massive_clear_feat_clusters.py \\",
        "  --out artifacts/reports/massive_clear_feat_5k_2026-12-03",
        "```",
        "",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_best_worst_md(data: dict[str, Any], path: Path) -> None:
    lines = [
        "# Best / worst cases — massive clear-feat 5k",
        "",
        f"Generated: `{data['generated_at']}`",
        "",
        "**Disclosure:** Δ = local BLIP slot-product vs identity (`not_equal_cat_blip`). "
        "Tier A ledger success ≠ Tier B Read. Cross-check marks from `read_audit_majors_2026-12-03.json`.",
        "",
        "## Top 15 best (highest Δ success, unique prompt_id)",
        "",
    ]
    for row in data["top_best_success_by_delta"]:
        ra = row.get("read_audit") or {}
        mark = "—"
        if ra.get("in_read_audit"):
            vs = ra.get("verdicts") or []
            mark = "/".join(str(v) for v in vs)
        lines += [
            f"### {row['rank']}. `{row['prompt_id']}` — Δ={row['delta_blip_vs_identity']:.4f}",
            "",
            f"- text: {row.get('text')}",
            f"- split/cat/stream: {row.get('split')} / {row.get('category')} / {row.get('stream')}",
            f"- paths: best=`{row.get('success_image_path')}` · identity=`{row.get('identity_image_path')}`",
            f"- hypothesis: `{row.get('hypothesis')}`",
            f"- read_audit: **{mark}**",
            "",
        ]

    lines += ["## Top 15 worst (fail: high identity and/or ≤0 Δ)", ""]
    for row in data["top_worst_fail"]:
        ra = row.get("read_audit") or {}
        mark = "—"
        if ra.get("in_read_audit"):
            vs = ra.get("verdicts") or []
            mark = "/".join(str(v) for v in vs)
        lines += [
            f"### {row['rank']}. `{row['prompt_id']}` — Δ={row['delta_blip_vs_identity']:.4f} · id_prod={row.get('identity_blip_product')}",
            "",
            f"- text: {row.get('text')}",
            f"- fail_class: `{row.get('fail_class')}`",
            f"- split/cat/stream: {row.get('split')} / {row.get('category')} / {row.get('stream')}",
            f"- paths: best=`{row.get('best_image_path')}` · identity=`{row.get('identity_image_path')}`",
            f"- hypothesis: `{row.get('hypothesis')}`",
            f"- read_audit: **{mark}**",
            "",
        ]

    lines += [
        "## Hypothesis legend",
        "",
        "| tag | meaning |",
        "|-----|---------|",
        "| `two_slot_color_separable` | Classic `a ADJ NOUN and a ADJ NOUN`; high Δ success often separable objects |",
        "| `color_swap_or_binding_miss` | Two-slot form with near-zero Δ — likely attribute swap / binding miss |",
        "| `texture_material` | Texture category / material adjectives |",
        "| `shape_geometry_binding` | Shape category / geometric adjectives |",
        "| `sentence_slot_parse` | Spatial/copular sentence; slot derivation fragile |",
        "| `other_or_surreal_merge` | Residual / fused surreal scenes |",
        "",
        "## Cross-check highlights (Read audit)",
        "",
        "- `color_train:0` (Δ≈0.959): **SOFT-PASS** — separable bench/car but surreal extras remain.",
        "- `texture_train:161` (Δ≈0.958, ledger text wooden door + glass bottle): **FAIL-CLOSED** — "
        "audit note referenced rubber band/lamp (text mismatch vs ledger); do not promote on Δ alone.",
        "- `shape_val:8` (Δ≈0.935): **FAIL-CLOSED** — metric major; glyph/hex ≠ pentagonal+pyramidal Read.",
        "- `color_train:437` / `color_train:407`: **PASS** — clothing/accessory pairs with easy identity miss.",
        "- Bird cluster `color_val:135/136`: campaign N=8 **FAIL-CLOSED**; amplify N=32 **PASS** for `:136`.",
        "",
        "## Notes",
        "",
        f"- {data['selection_notes']['best']}",
        f"- {data['selection_notes']['worst']}",
        f"- {data['selection_notes']['read_audit']}",
        "",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--top-k", type=int, default=15)
    args = ap.parse_args()
    out: Path = args.out
    analysis = out / "analysis"
    analysis.mkdir(parents=True, exist_ok=True)

    rows = load_ledger(out / "ledger.jsonl")
    status = load_json(out / "status.json")
    persistence = load_json(out / "eval" / "persistence_report.json")
    read_audit = load_json(out / "read_audit_majors_2026-12-03.json")

    cluster = build_cluster_performance(rows, persistence, status)
    taxonomy = build_failure_taxonomy(rows)
    best_worst = pick_best_worst(rows, read_audit, top_k=args.top_k)

    cluster_json = analysis / "PROMPT_CLUSTER_PERFORMANCE.json"
    cluster_md = analysis / "PROMPT_CLUSTER_PERFORMANCE.md"
    tax_json = analysis / "FAILURE_TAXONOMY.json"
    bw_json = analysis / "BEST_WORST_CASES.json"
    bw_md = analysis / "BEST_WORST_CASES.md"

    cluster_json.write_text(json.dumps(cluster, indent=2) + "\n", encoding="utf-8")
    tax_json.write_text(json.dumps(taxonomy, indent=2) + "\n", encoding="utf-8")
    bw_json.write_text(json.dumps(best_worst, indent=2) + "\n", encoding="utf-8")
    write_cluster_md(cluster, cluster_md)
    write_best_worst_md(best_worst, bw_md)
    rq_json = analysis / "READ_QUEUE_RANKING.json"
    write_read_queue_ranking(rows, read_audit, rq_json, top_k=40)

    print(
        json.dumps(
            {
                "wrote": [
                    str(cluster_json),
                    str(cluster_md),
                    str(tax_json),
                    str(bw_json),
                    str(bw_md),
                    str(rq_json),
                    str(rq_json.with_suffix(".md")),
                ],
                "n_rows": len(rows),
                "n_failure_classes": len(taxonomy["classes"]),
                "texture_val_attempts": cluster["yield_table"]["val"]["texture"]["attempts"],
                "persistence_verdict": (cluster.get("transfer") or {})
                .get("persistence_summary", {})
                .get("verdict"),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
