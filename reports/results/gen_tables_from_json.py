#!/usr/bin/env python3
"""Regenerate reports/results/auto/*.tex from measured JSON.

Writes validation-MSE tables when artifacts exist.
Held-out tables remain TBD stubs unless real held-out JSON appears later.
Does not invent VQA, recovery, FID, or latency comparisons.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ART = ROOT / "artifacts"
OUT = Path(__file__).resolve().parent / "auto"


def esc(s: object) -> str:
    return str(s).replace("_", "\\_").replace("%", "\\%")


def write_selection() -> None:
    path = ART / "kaggle_selection_bundle_v1" / "selection.json"
    if not path.is_file():
        (OUT / "selection_val_mse.tex").write_text(
            "\\textit{TBD: artifacts/kaggle\\_selection\\_bundle\\_v1/selection.json missing.}\n"
        )
        return
    sel = json.loads(path.read_text())
    lines = [
        "% AUTO-GENERATED from artifacts/kaggle_selection_bundle_v1/selection.json",
        "% Metric: validation latent MSE only. NOT held-out VQA / FID / latency.",
        "\\begin{center}\\small",
        "\\begin{tabular}{llrl}",
        "\\toprule",
        "Mapper & Trial & Val latent MSE & Checkpoint SHA256 (prefix)\\\\",
        "\\midrule",
    ]
    for m in ("m1", "m2", "m3"):
        s = sel["selected"][m]
        sha = s["checkpoint_sha256"][:12] + "\\ldots"
        lines.append(
            f"{m.upper()} & {s['trial_index']} & {s['validation_mse']:.8g} & \\texttt{{{sha}}}\\\\"
        )
    lines += [
        "\\bottomrule",
        "\\end{tabular}",
        "\\par\\vspace{0.3em}\\parbox{0.95\\linewidth}{\\footnotesize Preliminary selection on validation latent MSE only "
        "(\\path{artifacts/kaggle_selection_bundle_v1/selection.json}). Does not supply held-out image metrics.}",
        "\\end{center}",
        "",
    ]
    (OUT / "selection_val_mse.tex").write_text("\n".join(lines))


def write_path_suite() -> None:
    path_rows = []
    missing = []
    for p in (2, 3, 4, 5):
        report = (
            ART
            / f"kaggle_path{p}_suite_output"
            / f"path-suite-{p}-suitev1"
            / "suite_report.json"
        )
        if not report.is_file():
            missing.append(p)
            path_rows.append(
                {
                    "path": p,
                    "mode": "TBD",
                    "device": "TBD",
                    "planned": "TBD",
                    "ok": "TBD",
                    "trial": "TBD",
                    "mse": None,
                    "elapsed": None,
                }
            )
            continue
        r = json.loads(report.read_text())
        ss = r.get("suite_selection") or {}
        n_ok = sum(1 for t in r.get("trials") or [] if t.get("ok"))
        n_plan = len(r.get("planned_trials") or [])
        path_rows.append(
            {
                "path": p,
                "mode": r.get("mode", "TBD"),
                "device": r.get("device", "TBD"),
                "planned": n_plan,
                "ok": n_ok,
                "trial": ss.get("trial", "TBD"),
                "mse": ss.get("validation_mse"),
                "elapsed": r.get("elapsed_seconds"),
            }
        )

    lines = [
        "% AUTO-GENERATED from artifacts/kaggle_path{2,3,4,5}_suite_output/.../suite_report.json",
        "% Metric: suite_selection.validation_mse (validation latent MSE). NOT held-out VQA.",
        "\\begin{center}\\small",
        "\\begin{tabular}{lccccrr}",
        "\\toprule",
        "Path & Mode & Device & Trials (ok/planned) & Winner trial & Val latent MSE & Suite s\\\\",
        "\\midrule",
    ]
    for pr in path_rows:
        mse = f"{pr['mse']:.8g}" if isinstance(pr["mse"], (int, float)) else "TBD"
        elapsed = f"{pr['elapsed']:.1f}" if isinstance(pr["elapsed"], (int, float)) else "TBD"
        lines.append(
            f"{pr['path']} & {esc(pr['mode'])} & {esc(pr['device'])} & "
            f"{pr['ok']}/{pr['planned']} & {pr['trial']} & {mse} & {elapsed}\\\\"
        )
    note = (
        "Path-suite selection rule (from JSON when present): "
        "min recorded validation latent MSE among completed suite trials; first trial on ties. "
        "No official VQA, recovery, FID, or latency comparison is present in these suite reports."
    )
    if missing:
        note += f" Missing suite reports for path(s): {missing}."
    lines += [
        "\\bottomrule",
        "\\end{tabular}",
        f"\\par\\vspace{{0.3em}}\\parbox{{0.95\\linewidth}}{{\\footnotesize {note}}}",
        "\\end{center}",
        "",
    ]
    (OUT / "path_suite_val_mse.tex").write_text("\n".join(lines))


def _find_vqa_summary() -> Path | None:
    candidates = [
        ART / "kaggle_vqa_v9_primary" / "vqa_summary.json",
        ART / "kaggle_vqa_v9_primary" / "vqa-followup-vqav9" / "vqa_summary.json",
        ART / "kaggle_vqa_v8_primary" / "vqa_summary.json",
        ART / "kaggle_vqa_v2_primary" / "vqa-followup-vqav2" / "vqa_summary.json",
        ART / "kaggle_vqa_v2_primary" / "vqa_summary.json",
        ART / "heldout_vqa" / "vqa_summary.json",
    ]
    for path in ART.rglob("vqa_summary.json"):
        if path not in candidates:
            candidates.append(path)
    for path in candidates:
        if path.is_file():
            return path
    return None


def write_heldout_vqa() -> bool:
    """Write category×method VQA table from audited vqa_summary.json only."""
    path = _find_vqa_summary()
    out = OUT / "heldout_vqa_by_category.tex"
    if path is None:
        return False
    summary = json.loads(path.read_text())
    table = summary.get("by_category_method") or {}
    methods = summary.get("methods") or ["random", "teacher", "m1", "m2"]
    categories = sorted(table.keys())
    if not categories:
        return False
    lines = [
        f"% AUTO from {path.relative_to(ROOT)}",
        "% Official CompBench Disentangled BLIP-VQA means (compatibility-adapted evaluator).",
        "\\begin{center}\\footnotesize\\begin{tabular}{l" + "r" * len(methods) + "}",
        "\\toprule",
        "Category & " + " & ".join(m.upper() if len(m) <= 3 else m.capitalize() for m in methods) + " \\\\",
        "\\midrule",
    ]
    for cat in categories:
        row = table.get(cat) or {}
        cells = []
        for m in methods:
            v = row.get(m)
            cells.append(f"{v:.4f}" if isinstance(v, (int, float)) else "---")
        lines.append(esc(cat) + " & " + " & ".join(cells) + " \\\\")
    lines += [
        "\\bottomrule",
        "\\end{tabular}",
        f"\\par\\vspace{{0.3em}}\\parbox{{0.95\\linewidth}}{{\\footnotesize "
        f"Source: \\path{{{esc(path.relative_to(ROOT))}}}. "
        f"n\\_records={summary.get('n_records', 'TBD')}; M3 excluded if soft-failed. "
        f"Do not invent recovery without a predeclared teacher-gain gate.}}",
        "\\end{center}",
        "\\begin{center}",
        "\\includegraphics[width=0.92\\linewidth]{figures/measured/heldout_vqa_by_category.pdf}\\\\[0.25em]",
        "\\parbox{0.95\\linewidth}{\\footnotesize Same audited category$\\times$method means "
        "(compatibility-adapted Disentangled BLIP-VQA).}",
        "\\end{center}",
        "",
    ]
    out.write_text("\n".join(lines))
    print(f"wrote VQA table from {path}")
    write_heldout_vqa_overall(summary, path)
    write_heldout_recovery(summary)
    return True


def write_heldout_vqa_overall(summary: dict, path: Path) -> None:
    """Equal-category overall means from audited summary (not Recovery%)."""
    table = summary.get("by_category_method") or {}
    methods = summary.get("methods") or ["random", "teacher", "m1", "m2"]
    cats = sorted(table.keys())
    if not cats:
        return
    means = []
    for m in methods:
        vals = [table[c][m] for c in cats if isinstance(table.get(c, {}).get(m), (int, float))]
        if len(vals) != len(cats):
            return
        means.append(sum(vals) / len(vals))
    out = OUT / "heldout_vqa_overall.tex"
    header = " & ".join(m.upper() if len(m) <= 3 else m.capitalize() for m in methods)
    cells = " & ".join(f"{v:.4f}" for v in means)
    out.write_text(
        f"% AUTO equal-category overall means from {path.relative_to(ROOT)}\n"
        "\\begin{center}\\footnotesize\\begin{tabular}{l"
        + "r" * len(methods)
        + "}\n"
        "\\toprule\n"
        f"Aggregate & {header} \\\\\n"
        "\\midrule\n"
        f"Equal-category mean & {cells} \\\\\n"
        "\\bottomrule\n"
        "\\end{tabular}\n"
        f"\\par\\vspace{{0.3em}}\\parbox{{0.95\\linewidth}}{{\\footnotesize "
        f"Arithmetic mean of the {len(cats)} category means in "
        f"\\path{{{esc(path.relative_to(ROOT))}}}. Not Recovery\\%. "
        f"Compatibility-adapted evaluator; M3 omitted if soft-failed.}}\n"
        "\\end{center}\n"
    )
    print(f"wrote overall VQA means from {path}")


def write_heldout_recovery(summary: dict) -> None:
    """Withhold recovery until a positive teacher-gain gate is predeclared in summary."""
    out = OUT / "heldout_recovery.tex"
    gate = summary.get("teacher_gain_gate")
    table = summary.get("by_category_method") or {}
    methods = summary.get("methods") or []
    if not isinstance(gate, (int, float)) or gate <= 0:
        out.write_text(
            "% AUTO: recovery withheld — no positive teacher_gain_gate in vqa_summary.json.\n"
            "\\textit{TBD/BLOCKED: Recovery\\% withheld until a positive teacher-gain gate "
            "is predeclared (Eq.~\\eqref{eq:recovery}). Category VQA means are tabulated above; "
            "do not invent Recovery.}\n"
        )
        print("wrote recovery withheld (no gate)")
        return
    # Equal-category overall means
    cats = sorted(table.keys())
    if not cats:
        return
    means = {}
    for m in methods:
        vals = [table[c][m] for c in cats if isinstance(table.get(c, {}).get(m), (int, float))]
        if len(vals) != len(cats):
            out.write_text(
                "% AUTO: recovery withheld — incomplete category coverage.\n"
                "\\textit{TBD/BLOCKED: Recovery incomplete category coverage.}\n"
            )
            return
        means[m] = sum(vals) / len(vals)
    r_rand, r_tch = means.get("random"), means.get("teacher")
    if not isinstance(r_rand, (int, float)) or not isinstance(r_tch, (int, float)):
        return
    denom = r_tch - r_rand
    if denom < gate:
        out.write_text(
            f"% AUTO: recovery withheld — teacher gain {denom} < gate {gate}.\n"
            f"\\textit{{Recovery withheld: teacher$-$random ${denom:.6f}$ below gate ${gate}$.}}\n"
        )
        print("wrote recovery withheld (gate)")
        return
    lines = [
        f"% AUTO recovery from vqa_summary (gate={gate})",
        "\\begin{center}\\footnotesize\\begin{tabular}{lrr}",
        "\\toprule",
        "Method & Equal-cat mean & Recovery\\% \\\\",
        "\\midrule",
        f"random & {r_rand:.4f} & --- \\\\",
        f"teacher & {r_tch:.4f} & 100 \\\\",
    ]
    for m in methods:
        if m in ("random", "teacher"):
            continue
        r = means[m]
        rec = 100.0 * (r - r_rand) / denom
        lines.append(f"{esc(m)} & {r:.4f} & {rec:.2f} \\\\")
    lines += [
        "\\bottomrule",
        "\\end{tabular}",
        f"\\par\\vspace{{0.3em}}\\parbox{{0.95\\linewidth}}{{\\footnotesize "
        f"Gate $\\tau={gate}$; equal-category means over {', '.join(esc(c) for c in cats)}. "
        f"Compatibility-adapted VQA; not an independent replication.}}",
        "\\end{center}",
        "",
    ]
    out.write_text("\n".join(lines))
    print("wrote recovery table")


def ensure_heldout_stubs() -> None:
    stubs = {
        "heldout_vqa_by_category.tex": "Official held-out Disentangled BLIP-VQA by category and method.",
        "heldout_latent_mse_cosine.tex": "Held-out original-unit latent MSE and correction cosine.",
        "heldout_latency_memory.tex": "Held-out mapper-only and end-to-end latency / peak memory.",
        "heldout_recovery.tex": "Gated teacher-improvement recovery on held-out VQA.",
        "heldout_fid.tex": "FID only if reference and protocol are defensible.",
    }
    wrote_vqa = write_heldout_vqa()
    for name, note in stubs.items():
        if name == "heldout_vqa_by_category.tex" and wrote_vqa:
            continue
        path = OUT / name
        # Do not overwrite a future real table that no longer starts with PLACEHOLDER.
        if path.is_file() and not path.read_text().lstrip().startswith("% PLACEHOLDER"):
            continue
        path.write_text(
            "% PLACEHOLDER — regenerate when held-out artifacts exist.\n"
            f"% Intended content: {note}\n"
            f"\\textit{{TBD/BLOCKED: {note} No accepted held-out artifact yet.}}\n"
        )


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    write_selection()
    write_path_suite()
    ensure_heldout_stubs()
    print(f"Wrote tables under {OUT}")


if __name__ == "__main__":
    main()
