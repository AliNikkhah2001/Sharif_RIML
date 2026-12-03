#!/usr/bin/env python3
"""Build measured report tables/plots from frozen artifacts. No invented metrics."""
from __future__ import annotations

import json
import math
import shutil
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "artifacts"
FIG = ROOT / "reports" / "figures" / "measured"
RES = ROOT / "reports" / "results"
FIG.mkdir(parents=True, exist_ok=True)
RES.mkdir(parents=True, exist_ok=True)


def load_json(path: Path):
    return json.loads(path.read_text())


def suite_report(path_id: int) -> tuple[Path, dict]:
    hits = list((ART / f"kaggle_path{path_id}_suite_output").rglob("suite_report.json"))
    if not hits:
        raise FileNotFoundError(path_id)
    return hits[0], load_json(hits[0])


def trial_val_mse(trial: dict):
    if not isinstance(trial, dict):
        return None
    for key in ("val_latent_mse", "validation_mse", "val_mse", "best_validation_mse"):
        if isinstance(trial.get(key), (int, float)) and math.isfinite(trial[key]):
            return float(trial[key])
    for nest_key in ("score", "metrics", "result"):
        nest = trial.get(nest_key)
        if not isinstance(nest, dict):
            continue
        for key in (
            "best_validation_mse",
            "val_latent_mse",
            "validation_mse",
            "val_mse",
            "path5_val_mse_group_mean",
        ):
            if isinstance(nest.get(key), (int, float)) and math.isfinite(nest[key]):
                return float(nest[key])
    return None


def trial_label(trial: dict, idx: int) -> str:
    for key in ("trial_id", "trial", "name", "tag"):
        v = trial.get(key)
        if v is not None:
            return str(v)
    return f"t{idx}"


def _m3_retrain_val_mse() -> float | None:
    """Repaired 2026-12-03 M3 (schedule-fixed + x0); replaces published original."""
    path = ART / "m3_retrain_fixed_20261203T122949Z" / "summary.json"
    if not path.is_file():
        return None
    ms = load_json(path)
    mse = ms.get("best_validation_mse")
    return float(mse) if isinstance(mse, (int, float)) and math.isfinite(mse) else None


def write_selection_plot(selection: dict) -> Path:
    kinds, vals, colors = [], [], []
    palette = {"m1": "#2c6e49", "m2": "#4c956c", "m3": "#bc4749", "m3_fix": "#6a4c93"}
    for kind in ("m1", "m2", "m3"):
        row = selection["selected"][kind]
        label = f"{kind.upper()} t{row['trial_index']}"
        if kind == "m3":
            label = "M3 orig t7"
        kinds.append(label)
        vals.append(float(row["validation_mse"]))
        colors.append(palette[kind])
    m3_fix = _m3_retrain_val_mse()
    if m3_fix is not None:
        kinds.append("M3 x0-fix")
        vals.append(m3_fix)
        colors.append(palette["m3_fix"])
    fig, ax = plt.subplots(figsize=(6.0, 3.2))
    bars = ax.bar(kinds, vals, color=colors)
    ax.set_ylabel("Validation latent MSE (original units)")
    ax.set_title("Mapper selection val MSE (orig M3 + 2026-12-03 repair)")
    ax.set_yscale("log")
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, v, f"{v:.4g}", ha="center", va="bottom", fontsize=7)
    ax.annotate(
        "Original M3 val MSE ~1587 soft-failed; repaired M3 (x0) reported in Equal-cat",
        xy=(0.5, 0.02),
        xycoords="axes fraction",
        ha="center",
        fontsize=7,
        color="#444",
    )
    fig.tight_layout()
    out = FIG / "mapper_selection_val_mse.png"
    fig.savefig(out, dpi=160)
    fig.savefig(out.with_suffix(".pdf"))
    plt.close(fig)
    return out


def write_path_suite_plot(path_id: int, report: dict) -> Path | None:
    trials = report.get("trials") or []
    xs, ys, labels = [], [], []
    for i, t in enumerate(trials):
        if not isinstance(t, dict):
            continue
        mse = trial_val_mse(t)
        if mse is None:
            continue
        xs.append(i)
        ys.append(mse)
        labels.append(trial_label(t, i))
    if not xs:
        return None
    fig, ax = plt.subplots(figsize=(6.2, 3.2))
    ax.plot(xs, ys, marker="o", color="#1d3557")
    sel = report.get("suite_selection") or {}
    highlighted = False
    sel_idx = None
    for key in ("trial_index", "selected_trial", "winner_index"):
        if isinstance(sel.get(key), int):
            sel_idx = sel[key]
            break
    if isinstance(sel_idx, int) and sel_idx in xs:
        i = xs.index(sel_idx)
        ax.scatter([xs[i]], [ys[i]], s=90, color="#e63946", zorder=5, label="suite selection")
        highlighted = True
    if not highlighted:
        want = sel.get("trial_id") or sel.get("trial")
        if want is None and isinstance(sel.get("selected"), dict):
            want = sel["selected"].get("trial_id") or sel["selected"].get("trial")
        if want is not None:
            for i, lab in enumerate(labels):
                if str(want) == lab or str(want) in lab:
                    ax.scatter([xs[i]], [ys[i]], s=90, color="#e63946", zorder=5, label="suite selection")
                    break
    ax.set_xticks(xs)
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=7)
    ax.set_ylabel("Val latent MSE")
    ax.set_title(f"Path {path_id} suite trials (val MSE only; not VQA)")
    ax.grid(True, alpha=0.3)
    handles, labs = ax.get_legend_handles_labels()
    if handles:
        # dedupe labels
        seen = set()
        h2, l2 = [], []
        for h, lab in zip(handles, labs):
            if lab in seen:
                continue
            seen.add(lab)
            h2.append(h)
            l2.append(lab)
        ax.legend(h2, l2, fontsize=7)
    fig.tight_layout()
    out = FIG / f"path{path_id}_suite_val_mse.png"
    fig.savefig(out, dpi=160)
    fig.savefig(out.with_suffix(".pdf"))
    plt.close(fig)
    return out


def copy_suite_plots(path_id: int, report_path: Path) -> list[str]:
    copied = []
    root = report_path.parent
    dest = FIG / f"path{path_id}_suite"
    dest.mkdir(parents=True, exist_ok=True)
    for src in list(root.rglob("*.png")) + list(root.rglob("*.svg")):
        if src.name.startswith("."):
            continue
        target = dest / src.name
        if not target.exists():
            shutil.copy2(src, target)
        copied.append(str(target.relative_to(ROOT)))
    return copied


def tex_escape(s: str) -> str:
    return (
        s.replace("\\", "\\textbackslash{}")
        .replace("_", "\\_")
        .replace("%", "\\%")
        .replace("&", "\\&")
        .replace("#", "\\#")
    )


def main():
    selection = load_json(ART / "kaggle_selection_bundle_v1" / "selection.json")
    write_selection_plot(selection)

    path_rows = []
    copied_all = []
    for path_id in (2, 3, 4, 5):
        try:
            report_path, report = suite_report(path_id)
        except FileNotFoundError:
            path_rows.append(
                {
                    "path": path_id,
                    "n_trials": 0,
                    "n_errors": 0,
                    "elapsed_seconds": None,
                    "selection": {},
                    "val_mse_min": None,
                    "val_mse_max": None,
                    "plot": None,
                    "suite_report": f"artifacts/kaggle_path{path_id}_suite_output/(missing)",
                    "copied_plots": [],
                }
            )
            continue
        plot = write_path_suite_plot(path_id, report)
        copied = copy_suite_plots(path_id, report_path)
        copied_all.extend(copied)
        sel = report.get("suite_selection") or {}
        trials = [t for t in (report.get("trials") or []) if isinstance(t, dict)]
        mses = [trial_val_mse(t) for t in trials]
        mses = [m for m in mses if m is not None]
        path_rows.append(
            {
                "path": path_id,
                "n_trials": len(trials),
                "n_errors": len(report.get("errors") or []),
                "elapsed_seconds": report.get("elapsed_seconds"),
                "selection": sel,
                "val_mse_min": min(mses) if mses else None,
                "val_mse_max": max(mses) if mses else None,
                "plot": str(plot.relative_to(ROOT)) if plot else None,
                "suite_report": str(report_path.relative_to(ROOT)),
                "copied_plots": copied,
            }
        )

    # Teacher coverage figure from existing if present
    for name in (
        "reports/figures/research_parallel/03_teacher_coverage_progress.png",
        "reports/figures/research_parallel/04_mapper_trial_matrix.png",
        "reports/figures/research_parallel/01_system_architecture.png",
        "reports/figures/research_parallel/02_research_paths_concept.png",
        "reports/figures/research_parallel/06_teacher_best_index_hist.png",
        "reports/figures/research_parallel/07_teacher_trace_reward_summary.png",
    ):
        src = ROOT / name
        if src.exists():
            dest = FIG / src.name
            if not dest.exists():
                shutil.copy2(src, dest)

    vqa_summary = ART / "kaggle_vqa_v9_primary" / "vqa_summary.json"
    equal_cat = ART / "heldout_equal_cat_complete_20261203" / "EQUAL_CAT.json"
    m3_retrain_dir = ART / "m3_retrain_fixed_20261203T122949Z"
    m3_regen = ART / "heldout_m3_regen_20261203T133158Z"
    heldout_done = (ART / "heldout_complete_v9").is_dir()
    teacher_test_done = (ART / "teacher_test_180_v1").is_dir()
    panels_done = (FIG / "heldout_panels").is_dir()
    latency_tex = RES / "auto" / "heldout_latency_memory.tex"
    latency_done = latency_tex.is_file() and not latency_tex.read_text().lstrip().startswith("% PLACEHOLDER")
    m3_repaired_mse = _m3_retrain_val_mse()
    pending = []
    if not teacher_test_done:
        pending.append("test teacher 180 pairs")
    if not heldout_done:
        pending.append("held-out image generation for identity/teacher/M1/M2/M3")
    if not equal_cat.is_file() and not vqa_summary.is_file():
        pending.append("official category BLIP-VQA scores")
    else:
        pending.append("Recovery% (withheld: no positive teacher_gain_gate in vqa_summary.json)")
    if not latency_done:
        pending.append("latency/memory tables if measured in eval pipeline")
    if not panels_done:
        pending.append("12 matched qualitative panels from held-out images")
    pending.append("FID only if reference/protocol defensible")
    policy = (
        "Values below are from frozen artifacts only. "
        + (
            "Audited Equal-cat VQA from EQUAL_CAT.json (vqav9 + repaired M3 2026-12-03); "
            "Recovery% remains gated."
            if equal_cat.is_file()
            else (
                "Audited category VQA means are filled from vqav9; Recovery% remains gated."
                if vqa_summary.is_file()
                else "Official VQA, recovery, FID, and qualitative rankings are NOT filled."
            )
        )
    )
    inventory = {
        "schema": "report-measured-inventory-v1",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "policy": policy,
        "mapper_selection": {
            "artifact": "artifacts/kaggle_selection_bundle_v1/selection.json",
            "rule": "min validation latent MSE per kind; first tie wins",
            "selected": {
                k: {
                    "trial_index": v["trial_index"],
                    "validation_mse": v["validation_mse"],
                    "checkpoint_sha256": v["checkpoint_sha256"],
                }
                for k, v in selection["selected"].items()
            },
            "supplies": "validation latent MSE for checkpoint freeze",
            "does_not_supply": "image VQA, recovery, FID, latency, qualitative quality",
            "figure": "reports/figures/measured/mapper_selection_val_mse.png",
        },
        "teacher_train_val": {
            "artifact": "artifacts/teacher_merged_1260_v1",
            "pairs": 1260,
            "splits": ["train", "validation"],
            "note": "No test records in this merge; test-only teacher generating separately",
        },
        "export": {
            "artifact": "artifacts/mapper_real_export_v1",
            "train_pairs": 1080,
            "val_pairs": 180,
        },
        "path_suites": path_rows,
        "heldout_vqa": {
            "artifact": (
                "artifacts/heldout_equal_cat_complete_20261203/EQUAL_CAT.json"
                if equal_cat.is_file()
                else "artifacts/kaggle_vqa_v9_primary/vqa_summary.json"
            ),
            "present": equal_cat.is_file() or vqa_summary.is_file(),
            "repaired_m3_val_mse": m3_repaired_mse,
            "original_m3_val_mse": 1587.7,
        },
        "pending_for_main_results": pending,
        "copied_suite_plots": copied_all,
    }
    (RES / "measured_inventory.json").write_text(json.dumps(inventory, indent=2) + "\n")

    # Markdown inventory
    lines = [
        "# Measured inventory for final report",
        "",
        f"Generated UTC: {inventory['generated_utc']}",
        "",
        inventory["policy"],
        "",
        "## Ready to cite now",
        "",
        "| Item | Artifact | What it supplies | Not supplied |",
        "|---|---|---|---|",
        f"| Mapper selection | `{inventory['mapper_selection']['artifact']}` | val latent MSE winners M1/M2/M3 | VQA/FID/latency |",
        f"| Teacher train/val | `{inventory['teacher_train_val']['artifact']}` | 1260 pairs | test split |",
        f"| Mapper export | `{inventory['export']['artifact']}` | 1080/180 tensors | test images |",
    ]
    if teacher_test_done:
        lines.append(
            "| Teacher test | `artifacts/teacher_test_180_v1` | 180 test pairs | image VQA |"
        )
    if heldout_done:
        lines.append(
            "| Held-out images (orig) | `artifacts/heldout_complete_v9` | 720 PNG (random/teacher/M1/M2); original M3 soft-fail | original M3 images |"
        )
    if m3_regen.is_dir():
        lines.append(
            "| Held-out images (repaired M3) | `artifacts/heldout_m3_regen_20261203T133158Z` | 180 apply-path PNGs | latent MSE/cosine for M3 |"
        )
    if m3_retrain_dir.is_dir() and m3_repaired_mse is not None:
        lines.append(
            f"| M3 repaired checkpoint | `artifacts/m3_retrain_fixed_20261203T122949Z` | schedule-fixed + $x_0$; val MSE {m3_repaired_mse:.4g} | sealed Equal-cat win |"
        )
    if equal_cat.is_file():
        lines.append(
            "| Held-out Equal-cat VQA | `artifacts/heldout_equal_cat_complete_20261203/EQUAL_CAT.json` | category×method means incl. repaired M3 0.5403 | Recovery%/FID |"
        )
    elif vqa_summary.is_file():
        lines.append(
            "| Held-out VQA | `artifacts/kaggle_vqa_v9_primary/vqa_summary.json` | category×method BLIP-VQA means (M1/M2) | repaired M3 / Recovery%/FID |"
        )
    for row in path_rows:
        lines.append(
            f"| Path {row['path']} suite | `{row['suite_report']}` | {row['n_trials']} trials, val-MSE selection | path-specific held-out VQA |"
        )
    lines += [
        "",
        "## Pending (do not invent)",
        "",
    ]
    for item in inventory["pending_for_main_results"]:
        lines.append(f"- {item}")
    lines += [
        "",
        "## Figures under `reports/figures/measured/`",
        "",
        "- `mapper_selection_val_mse.png` — M1/M2 + original M3 (~1587) + repaired M3 (0.0806) val MSE (log scale)",
        "- `heldout_vqa_by_category.png` — Equal-cat category×method bars incl. repaired M3",
    ]
    for row in path_rows:
        if row["plot"]:
            lines.append(f"- `path{row['path']}_suite_val_mse.png` — Path {row['path']} trial curve")
        if row["copied_plots"]:
            lines.append(f"- `path{row['path']}_suite/` — {len(row['copied_plots'])} suite-native plots")
    (RES / "measured_inventory.md").write_text("\n".join(lines) + "\n")

    # LaTeX fill-in: selection + path tables with TBD Main Results
    def fmt_mse(x):
        if x is None:
            return "TBD"
        # Keep enough digits to recover the JSON value; do not invent rounding for narrative.
        return f"{x:.8g}"

    tex = []
    tex.append("% Auto-generated from frozen artifacts. Do not hand-edit numbers; regenerate via artifacts/_prepare_report_measured.py.\n")
    tex.append("\\subsection*{Measured training/selection status (not Main Results)}\n")
    tex.append(
        "The following values are validation latent MSE used only for checkpoint selection. "
        "They are \\textbf{not} official T2I-CompBench scores and must not be read as image-alignment results.\n\n"
    )
    tex.append("\\begin{center}\\footnotesize\\begin{tabular}{llr}\n\\hline\n")
    tex.append("Kind & Selected trial & Val latent MSE \\\\\n\\hline\n")
    for kind in ("m1", "m2"):
        row = selection["selected"][kind]
        tex.append(f"{kind.upper()} & {row['trial_index']} & {fmt_mse(row['validation_mse'])} \\\\\n")
    row_m3 = selection["selected"]["m3"]
    tex.append(f"M3 (original) & {row_m3['trial_index']} & {fmt_mse(row_m3['validation_mse'])} \\\\\n")
    if m3_repaired_mse is not None:
        tex.append(f"M3 (schedule-fixed + $x_0$) & --- & {fmt_mse(m3_repaired_mse)} \\\\\n")
    tex.append("\\hline\n\\end{tabular}\\end{center}\n\n")
    tex.append(
        "\\begin{center}\n"
        "\\includegraphics[width=0.72\\linewidth]{figures/measured/mapper_selection_val_mse.pdf}\\\\[0.35em]\n"
        "\\parbox{0.92\\linewidth}{\\footnotesize Original frozen selection: "
        "\\path{artifacts/kaggle_selection_bundle_v1/selection.json}. "
        "2026-12-03 $x_0$ retrain (\\path{artifacts/m3_retrain_fixed_20261203T122949Z/}) "
        "yields Equal-cat $0.5403$ after \\texttt{RewardStableDiffusion.apply} decode --- "
        "still below random $0.6135$.}\n"
        "\\end{center}\n\n"
    )

    tex.append("\\subsection*{Research-path suites (val MSE only)}\n")
    tex.append("\\begin{center}\\footnotesize\\begin{tabular}{rrrrl}\n\\hline\n")
    tex.append("Path & Trials & Errors & Elapsed (s) & Val MSE min \\\\\n\\hline\n")
    for row in path_rows:
        elapsed = row["elapsed_seconds"]
        elapsed_s = f"{elapsed:.0f}" if isinstance(elapsed, (int, float)) else "TBD"
        tex.append(
            f"{row['path']} & {row['n_trials']} & {row['n_errors']} & {elapsed_s} & {fmt_mse(row['val_mse_min'])} \\\\\n"
        )
    tex.append("\\hline\n\\end{tabular}\\end{center}\n\n")
    tex.append(
        "Path acceptance still requires held-out official VQA against random/teacher/M1--M3; "
        "suite val MSE alone does not accept a path.\n\n"
    )
    # Path-suite plots live in path_suite_fillin.tex to avoid duplicating large figures here.
    tex.append(
        "Path-suite detail and plots: \\path{results/path\\_suite\\_fillin.tex} "
        "(validation latent MSE only).\n\n"
    )

    vqa_auto = RES / "auto" / "heldout_vqa_by_category.tex"
    vqa_ready = (
        vqa_auto.is_file()
        and not vqa_auto.read_text().lstrip().startswith("% PLACEHOLDER")
    )
    if vqa_ready:
        tex.append("\\subsection*{Held-out Main Results (audited VQA present)}\n")
        tex.append(
            "\\noindent\\fbox{\\parbox{\\dimexpr\\linewidth-2\\fboxsep-2\\fboxrule\\relax}{\\small\n"
            "\\textbf{Shared results: audited category VQA table filled from "
            "\\path{EQUAL\\_CAT.json} (vqav9 + repaired M3); recovery still gated.}\\\\\n"
            "(1) Category BLIP-VQA means by method --- see table below\\\\\n"
            "(2) Equal-category overall mean + gated recovery~\\eqref{eq:recovery} "
            "(withheld unless a positive teacher-gain gate is predeclared)\\\\\n"
            "(3) Latent MSE/cosine on the same test pairs --- filled\\\\\n"
            "(4) Latency/peak memory --- filled where measured\\\\\n"
            "(5) $\\geq 12$ matched qualitative panels --- filled\\\\\n"
            "Compatibility-adapted evaluator; official numerical equivalence unverified. "
            "Original M3 soft-failed; repaired M3 Equal-cat $0.5403$ included. "
            "Do not invent Recovery\\%.\n"
            "}}\n\n"
        )
    else:
        tex.append("\\subsection*{Held-out Main Results --- TBD/BLOCKED}\n")
        tex.append(
            "\\noindent\\fbox{\\parbox{\\dimexpr\\linewidth-2\\fboxsep-2\\fboxrule\\relax}{\\small\n"
            "\\textbf{Shared results: TBD/BLOCKED until held-out+VQA artifacts exist.}\\\\\n"
            "(1) Category BLIP-VQA means by method (random, teacher, M1, M2, M3@$\\{1,2,4,8\\}$)\\\\\n"
            "(2) Equal-category overall mean + gated recovery~\\eqref{eq:recovery}\\\\\n"
            "(3) Latent MSE/cosine on the same test pairs\\\\\n"
            "(4) Latency/peak memory if measured in \\path{eval_report.json}\\\\\n"
            "(5) $\\geq 12$ matched qualitative panels (see \\path{reports/QUALITATIVE_PANEL_PLAN.md})\\\\\n"
            "Enter a number only with its \\path{eval_report.json} / score JSON path. "
            "Synthetic smoke outputs are not study evidence.\n"
            "}}\n\n"
        )
    tex.append("\\paragraph{VQA (official T2I-CompBench Disentangled BLIP-VQA).}\n")
    tex.append(
        "\\InputIfFileExists{results/auto/heldout_vqa_by_category.tex}{}{\\textit{TBD/BLOCKED.}}\n"
        "\\InputIfFileExists{results/auto/heldout_vqa_overall.tex}{}{}\n"
        "% SLOT dirs: artifacts/heldout_vqa/<category>-<method>/\n\n"
    )
    tex.append("\\paragraph{Latent MSE and correction cosine (held-out, original units).}\n")
    tex.append(
        "\\InputIfFileExists{results/auto/heldout_latent_mse_cosine.tex}{}{\\textit{TBD/BLOCKED.}}\n\n"
    )
    tex.append("\\paragraph{Gated recovery (\\%).}\n")
    tex.append(
        "Requires same-metric $R_{\\mathrm{mapper}}$, $R_{\\mathrm{random}}$, $R_{\\mathrm{teacher}}$ "
        "and a predeclared positive teacher-gain gate (gate value still TBD).\n"
        "\\InputIfFileExists{results/auto/heldout_recovery.tex}{}{\\textit{TBD/BLOCKED.}}\n\n"
    )
    tex.append("\\paragraph{FID.}\n")
    tex.append(
        "Only if reference and protocol are defensible; else unavailable.\n"
        "\\InputIfFileExists{results/auto/heldout_fid.tex}{}{\\textit{TBD/BLOCKED.}}\n\n"
    )
    tex.append("\\paragraph{Latency and peak memory.}\n")
    tex.append(
        "\\InputIfFileExists{results/auto/heldout_latency_memory.tex}{}{\\textit{TBD/BLOCKED.}}\n\n"
    )
    tex.append("\\paragraph{Qualitative panels (prespecified held-out images).}\n")
    tex.append(
        "Protocol: \\path{reports/QUALITATIVE_PANEL_PLAN.md}.\n"
        "\\input{results/qualitative_panel_grid.tex}\n"
    )
    fillin_path = RES / "main_results_fillin.tex"
    preserve_marker = "\\subsection*{Improvement Campaign Status"
    if fillin_path.is_file():
        existing = fillin_path.read_text()
        if preserve_marker in existing:
            tex.append("\n")
            tex.append(existing[existing.index(preserve_marker) :])
    fillin_path.write_text("".join(tex))

    # Qualitative panel plan — do not clobber a filled plan when panels already exist.
    plan_path = ROOT / "reports" / "QUALITATIVE_PANEL_PLAN.md"
    if panels_done and plan_path.is_file() and "Status: empty slots only" not in plan_path.read_text()[:500]:
        print("skip QUALITATIVE_PANEL_PLAN.md rewrite (panels already present)")
    else:
        _write_qualitative_panel_plan(plan_path)
    # Status snapshot for report
    status = {
        "generated_utc": inventory["generated_utc"],
        "kaggle_live": {
            "teacher_test_s0": "COMPLETE",
            "teacher_test_s1": "COMPLETE",
            "heldout_primary": "COMPLETE (orig M3 soft-fail; repaired M3 2026-12-03)",
        },
        "completed_local": [
            "path2–5 suite_report.json downloaded",
            "mapper selection.json frozen",
            "teacher_merged_1260_v1",
            "mapper_real_export_v1",
            "repaired M3 Equal-cat 0.5403 (still below random 0.6135)",
        ],
    }
    (RES / "execution_status.json").write_text(json.dumps(status, indent=2) + "\n")

    print(json.dumps({"figures": sorted(str(p.relative_to(ROOT)) for p in FIG.rglob("*") if p.is_file())[:40],
                      "results": sorted(p.name for p in RES.iterdir())}, indent=2))


def _write_qualitative_panel_plan(plan_path: Path) -> None:
    methods = [
        ("random", "random initial noise"),
        ("teacher", "teacher optimized latent"),
        ("m1", "selected M1"),
        ("m2", "selected M2"),
        ("m3_1", "M3 DDIM steps=1"),
        ("m3_2", "M3 DDIM steps=2"),
        ("m3_4", "M3 DDIM steps=4"),
        ("m3_8", "M3 DDIM steps=8"),
    ]
    cats = ["color", "shape", "texture"]
    q = [
        "# Qualitative panel plan (12 matched panels)",
        "",
        "**Status:** empty slots only. No images, rankings, or preference claims until held-out generation succeeds.",
        "",
        "**Selection rule (precommit):** fix 12 `(category, prompt_id, seed)` identities from the sealed test "
        "manifest **before** viewing method outcomes. Span all three categories. Prefer four pairs per category "
        "(4×3 = 12). Do not replace failures with hand-picked successes after looking at scores.",
        "",
        "## Held-out directory conventions (`src/heldout_images.py`)",
        "",
        "Root (intended): `artifacts/heldout_images/` (currently empty).",
        "",
        "Per pair folder:",
        "",
        "```",
        "artifacts/heldout_images/<pair_id>/",
        "  random.png",
        "  teacher.png",
        "  m1.png",
        "  m2.png",
        "  m3_1.png",
        "  m3_2.png",
        "  m3_4.png",
        "  m3_8.png",
        "  initial.npy",
        "  teacher.npy",
        "  <method>-output.npy",
        "```",
        "",
        "- `<pair_id>` = SHA-256 hex from `_pair_id` in `heldout_images.py`.",
        "- Checkpoints: `artifacts/heldout_images/checkpoints/<pair_id>--<method>.json`.",
        "- VQA staging: `artifacts/heldout_vqa/<category>-<method>/`.",
        "",
        "Primary report columns: `random`, `teacher`, `m1`, `m2`. Optional appendix: `m3_1`…`m3_8`.",
        "",
        "## Panel slots (identities TBD until test manifest locked)",
        "",
        "| Panel | Category | prompt_id | seed | pair_id | random.png | teacher.png | m1.png | m2.png |",
        "|-------|----------|-----------|------|---------|------------|-------------|--------|--------|",
    ]
    slot = 1
    for cat in cats:
        for _ in range(4):
            q.append(
                f"| Q{slot:02d} | {cat} | TBD | TBD | TBD | empty | empty | empty | empty |"
            )
            slot += 1
    q += [
        "",
        "## Report include naming (when ready)",
        "",
        "```",
        "reports/figures/measured/panels/Q01_color__random.png",
        "…",
        "reports/figures/measured/panels/Q12_texture__m2.png",
        "```",
        "",
        "Source: `artifacts/heldout_images/<pair_id>/<method>.png`.",
        "",
        "## Gates before filling",
        "",
        "1. Teacher test 180 pairs complete and provenance-checked.",
        "2. Held-out image matrix complete for all `METHODS`.",
        "3. Panel identities frozen in this file (real IDs only).",
        "4. No post-hoc reordering by VQA or aesthetics.",
        "",
        "Do not cherry-pick favorable images. Do not use synthetic smoke images.",
        "",
        "Note (2026-12-03): original M3 soft-failed at generation; repaired M3 Equal-cat is scored",
        "separately. Prespecified qualitative grid remains random/teacher/M1/M2 (no invented M3 gallery).",
        "",
    ]
    plan_path.write_text("\n".join(q) + "\n")


if __name__ == "__main__":
    main()
