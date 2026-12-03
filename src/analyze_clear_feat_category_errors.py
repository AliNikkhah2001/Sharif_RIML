#!/usr/bin/env python3
"""Per-category / geometry-cluster error quantization for clear-feat campaign.

CPU-only. Reads ledger + Read audits + failure taxonomy. not_equal_cat_blip.
"""
from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "artifacts/reports/massive_clear_feat_5k_2026-12-03"

GEOM_KW = re.compile(
    r"pentagon|pyramid|conical|cone|spherical|sphere|triangular|triangle|"
    r"diamond|oblong|cylindrical|cylinder|hexagon|cubic|cube|teardrop|volcano",
    re.I,
)
RARE_NOUN_KW = re.compile(
    r"\b(bird|mouse|cake|tin|fly|squirrel|giraffe|elephant|hippo|cardinal|sheep)\b",
    re.I,
)
SENTENCE_KW = re.compile(r"\b(the|with|and a|sitting|hangs|looking|standing)\b", re.I)


def cluster_label(text: str, category: str) -> str:
    t = text or ""
    if category == "shape" and GEOM_KW.search(t):
        return "shape_fine_geometry"
    if category == "color" and RARE_NOUN_KW.search(t):
        return "color_rare_noun"
    if category == "texture":
        return "texture_material"
    if len(t.split()) >= 10 or ("," in t and "and" in t.lower()):
        return f"{category}_sentence_like"
    if " and " in t.lower():
        return f"{category}_two_slot_np"
    return f"{category}_other"


def main() -> int:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()
    out: Path = args.out
    rows = [json.loads(L) for L in (out / "ledger.jsonl").open(encoding="utf-8")]
    audits = {}
    for p in sorted(out.glob("read_audit_majors_*.json")):
        for a in json.loads(p.read_text(encoding="utf-8")).get("audits") or []:
            audits[a["prompt_id"]] = a

    # completed attempts only for rates
    by_cat = defaultdict(lambda: Counter())
    by_cluster = defaultdict(lambda: Counter())
    read_by_cat = defaultdict(Counter)
    read_by_cluster = defaultdict(Counter)
    delta_sum = defaultdict(float)
    delta_n = defaultdict(int)

    for r in rows:
        if r.get("error"):
            cat = r.get("category") or "unk"
            by_cat[cat]["errors"] += 1
            by_cat[cat]["attempts"] += 1
            cl = cluster_label(r.get("text") or "", cat)
            by_cluster[cl]["errors"] += 1
            by_cluster[cl]["attempts"] += 1
            continue
        cat = r.get("category") or "unk"
        cl = cluster_label(r.get("text") or "", cat)
        by_cat[cat]["attempts"] += 1
        by_cluster[cl]["attempts"] += 1
        if r.get("split") == "train":
            by_cat[cat]["train_attempts"] += 1
            by_cluster[cl]["train_attempts"] += 1
        else:
            by_cat[cat]["val_attempts"] += 1
            by_cluster[cl]["val_attempts"] += 1
        d = r.get("delta_blip_vs_identity")
        if d is not None:
            delta_sum[cat] += float(d)
            delta_n[cat] += 1
            delta_sum[cl] += float(d)
            delta_n[cl] += 1
        if r.get("success"):
            by_cat[cat]["success"] += 1
            by_cluster[cl]["success"] += 1
            if r.get("split") == "train":
                by_cat[cat]["train_success"] += 1
                by_cluster[cl]["train_success"] += 1
            else:
                by_cat[cat]["val_success"] += 1
                by_cluster[cl]["val_success"] += 1
        if r.get("major_improvement"):
            by_cat[cat]["major"] += 1
            by_cluster[cl]["major"] += 1

    # Read audits join on prompt category via ledger text lookup
    pid_meta = {}
    for r in rows:
        pid_meta.setdefault(r["prompt_id"], {"text": r.get("text"), "category": r.get("category")})
    for pid, a in audits.items():
        meta = pid_meta.get(pid) or {"text": a.get("text"), "category": "unk"}
        cat = meta.get("category") or "unk"
        cl = cluster_label(meta.get("text") or a.get("text") or "", cat)
        v = a.get("verdict") or "UNK"
        read_by_cat[cat][v] += 1
        read_by_cluster[cl][v] += 1

    def pack(counter_map):
        out_rows = []
        for key, c in sorted(counter_map.items()):
            att = c["attempts"] or 1
            succ = c["success"]
            maj = c["major"]
            tr_a = c["train_attempts"]
            tr_s = c["train_success"]
            va_a = c["val_attempts"]
            va_s = c["val_success"]
            out_rows.append(
                {
                    "key": key,
                    "attempts": c["attempts"],
                    "errors": c["errors"],
                    "success": succ,
                    "major": maj,
                    "success_rate": succ / att if c["attempts"] else None,
                    "major_rate": maj / att if c["attempts"] else None,
                    "error_rate": c["errors"] / att if c["attempts"] else None,
                    "mean_delta": (delta_sum[key] / delta_n[key]) if delta_n[key] else None,
                    "train_success_rate": (tr_s / tr_a) if tr_a else None,
                    "val_success_rate": (va_s / va_a) if va_a else None,
                    "transfer_gap_val_minus_train": (
                        ((va_s / va_a) if va_a else None)
                        if tr_a and va_a
                        else None
                    ),
                }
            )
            if tr_a and va_a:
                out_rows[-1]["transfer_gap_val_minus_train"] = (va_s / va_a) - (tr_s / tr_a)
        # sort worst success_rate first among keys with attempts>=20
        out_rows.sort(key=lambda r: (r["success_rate"] is None, r["success_rate"] or 0))
        return out_rows

    cat_rows = pack(by_cat)
    cluster_rows = pack(by_cluster)
    # worst clusters with enough mass
    worst = [r for r in cluster_rows if (r["attempts"] or 0) >= 30][:8]
    best = sorted(
        [r for r in cluster_rows if (r["attempts"] or 0) >= 30],
        key=lambda r: -(r["success_rate"] or 0),
    )[:8]

    report = {
        "schema": "clear_feat_category_error_quant_v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "not_equal_cat_blip": True,
        "n_ledger_rows": len(rows),
        "n_read_audits": len(audits),
        "by_category": cat_rows,
        "by_cluster": cluster_rows,
        "worst_clusters_n30": worst,
        "best_clusters_n30": best,
        "read_by_category": {k: dict(v) for k, v in sorted(read_by_cat.items())},
        "read_by_cluster": {k: dict(v) for k, v in sorted(read_by_cluster.items())},
        "optimize_priority": [w["key"] for w in worst],
        "agent_link": {
            "researcher": "identity ceiling + geometry/rare-noun Read gap; color transfer",
            "ml": "H1 N=32 on rare-noun/geometry; H5 Idea B on fine shape",
            "evaluator": "Tier A ≠ Equal-cat; grow Tier B on hard clusters",
        },
    }
    analysis = out / "analysis"
    analysis.mkdir(parents=True, exist_ok=True)
    jp = analysis / "CATEGORY_ERROR_QUANTIZATION.json"
    mp = analysis / "CATEGORY_ERROR_QUANTIZATION.md"
    jp.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    lines = [
        "# Category / cluster error quantization\n\n",
        f"Generated: `{report['generated_at']}` · `not_equal_cat_blip`\n\n",
        "## By category (Tier A)\n\n",
        "| category | attempts | succ_rate | major_rate | err_rate | meanΔ | train_succ | val_succ | val−train |\n",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|\n",
    ]
    def fmt(x, pct=False, signed=False):
        if x is None:
            return ""
        if signed:
            return f"{x:+.3f}"
        return f"{x:.3f}"

    for r in sorted(cat_rows, key=lambda x: x["key"]):
        lines.append(
            f"| {r['key']} | {r['attempts']} | {fmt(r['success_rate'])} | {fmt(r['major_rate'])} | "
            f"{fmt(r['error_rate'])} | {fmt(r['mean_delta'])} | {fmt(r['train_success_rate'])} | "
            f"{fmt(r['val_success_rate'])} | {fmt(r['transfer_gap_val_minus_train'], signed=True)} |\n"
        )
    lines += [
        "\n## Worst clusters (n≥30 attempts)\n\n",
        "| cluster | attempts | succ_rate | major_rate | meanΔ |\n|---|---:|---:|---:|---:|\n",
    ]
    for r in worst:
        lines.append(
            f"| `{r['key']}` | {r['attempts']} | {r['success_rate']:.3f} | {r['major_rate']:.3f} | "
            f"{(r['mean_delta'] or 0):.3f} |\n"
        )
    lines += ["\n## Best clusters (n≥30)\n\n", "| cluster | attempts | succ_rate | major_rate |\n|---|---:|---:|---:|\n"]
    for r in best:
        lines.append(f"| `{r['key']}` | {r['attempts']} | {r['success_rate']:.3f} | {r['major_rate']:.3f} |\n")
    lines += [
        "\n## Tier B Read by category\n\n```json\n",
        json.dumps(report["read_by_category"], indent=2),
        "\n```\n\n## Tier B Read by cluster\n\n",
        "| cluster | PASS | SOFT-PASS | FAIL-CLOSED | P+S rate |\n",
        "|---|---:|---:|---:|---:|\n",
    ]
    for cl, vc in sorted(report["read_by_cluster"].items(), key=lambda kv: -(kv[1].get("FAIL-CLOSED", 0))):
        p, s, f = vc.get("PASS", 0), vc.get("SOFT-PASS", 0), vc.get("FAIL-CLOSED", 0)
        n = p + s + f
        ps = (p + s) / n if n else 0.0
        lines.append(f"| `{cl}` | {p} | {s} | {f} | {ps:.2f} |\n")
    lines += [
        "\n## Optimize next (aligned to agents)\n",
        "1. Worst clusters → H1 N=32 / H2 shortlist (rare noun + fine geometry).\n",
        "2. Shape fine geometry → H5 Idea B overlay after H1.\n",
        "3. Color transfer gap → H4 parser re-queue after natural restart.\n",
        "4. Do not claim Equal-cat from these rates.\n",
    ]
    mp.write_text("".join(lines), encoding="utf-8")
    print(json.dumps({"wrote": [str(jp), str(mp)], "worst": report["optimize_priority"][:5]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
