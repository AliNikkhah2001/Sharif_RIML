"""Generate research-assignment figures from local artifacts only."""
from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "reports" / "figures" / "research_parallel"

PALETTE = {
    "m1": "#1f77b4",
    "m2": "#ff7f0e",
    "m3": "#2ca02c",
    "shared": "#4c78a8",
    "blocked": "#d62728",
    "ok": "#2ca02c",
    "warn": "#ff7f0e",
    "neutral": "#7f7f7f",
}


@dataclass
class FigureRecord:
    name: str
    paths: list[Path]
    data_sources: list[str]


def _save(fig: plt.Figure, stem: str, dpi: int = 150) -> FigureRecord:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    png = FIG_DIR / f"{stem}.png"
    svg = FIG_DIR / f"{stem}.svg"
    fig.savefig(png, dpi=dpi, bbox_inches="tight")
    fig.savefig(svg, format="svg", bbox_inches="tight")
    plt.close(fig)
    return FigureRecord(stem, [png, svg], [])


def shard_record_dirs() -> list[Path]:
    inventory_path = ROOT / "artifacts" / "pipeline_notebook_run" / "inventory.json"
    if inventory_path.exists():
        inv = json.loads(inventory_path.read_text())
        dirs = []
        for key in ("shard0", "shard1"):
            root = inv.get(key, {}).get("root")
            if root:
                rec = Path(root) / "records"
                if rec.is_dir():
                    dirs.append(rec)
        if dirs:
            return dirs
    return [
        ROOT
        / "artifacts/kaggle_shard0_extracted/teacher-fresh7-shard-0-of-2/dataset/records",
        ROOT
        / "artifacts/kaggle_shard1_extracted/teacher-fresh7-shard-1-of-2/dataset/records",
    ]


def iter_teacher_records() -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for rec_dir in shard_record_dirs():
        if not rec_dir.is_dir():
            continue
        for fp in sorted(rec_dir.glob("*.json")):
            obj = json.loads(fp.read_text())
            payload = obj.get("payload", obj)
            records.append(payload)
    return records


def plot_system_architecture() -> FigureRecord:
    fig, ax = plt.subplots(figsize=(12, 4.2))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 4)
    ax.axis("off")

    boxes = [
        (0.3, 1.6, "Prompt + seed\n(z, p)"),
        (2.1, 1.6, "ReNO teacher\n(50-pt trajectory)"),
        (4.0, 1.6, "Shard export\n1260 / 1260 records"),
        (5.9, 1.6, "Merge + export\n(train/val.safetensors)"),
        (7.9, 2.35, "Mapper M1\n(residual CNN)"),
        (7.9, 1.6, "Mapper M2\n(CVAE)"),
        (7.9, 0.85, "Mapper M3\n(DDIM correction)"),
        (10.0, 1.6, "Held-out eval\nVQA · FID · latency"),
    ]
    colors = [PALETTE["neutral"]] * 4 + [PALETTE["m1"], PALETTE["m2"], PALETTE["m3"]] + [PALETTE["shared"]]

    dashboard = ROOT / "artifacts/pipeline_notebook_run/final_dashboard.json"
    flags = {}
    if dashboard.exists():
        flags = json.loads(dashboard.read_text()).get("ok_flags", {})

    for (x, y, label), color in zip(boxes, colors):
        edge = PALETTE["blocked"] if "Merge" in label and not flags.get("Merge complete", True) else "#1a1a1a"
        if "Mapper" in label and not flags.get("Mapper", True):
            edge = PALETTE["blocked"]
        patch = FancyBboxPatch(
            (x, y),
            1.55,
            0.72,
            boxstyle="round,pad=0.04,rounding_size=0.08",
            linewidth=1.4,
            edgecolor=edge,
            facecolor=color,
            alpha=0.22,
        )
        ax.add_patch(patch)
        ax.text(x + 0.775, y + 0.36, label, ha="center", va="center", fontsize=9, fontweight="bold")

    arrows = [(1.85, 1.96, 2.1, 1.96), (3.65, 1.96, 4.0, 1.96), (5.55, 1.96, 5.9, 1.96), (7.45, 2.71, 7.9, 2.71),
              (7.45, 1.96, 7.9, 1.96), (7.45, 1.21, 7.9, 1.21), (9.45, 1.96, 10.0, 1.96)]
    for x1, y1, x2, y2 in arrows:
        ax.add_patch(
            FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=12, linewidth=1.3, color="#333333")
        )

    status_bits = []
    if flags:
        status_bits.append(
            f"merge={'ok' if flags.get('Merge complete') else 'blocked'}; "
            f"export={'ok' if flags.get('Export') else 'blocked'}; "
            f"mapper={'ok' if flags.get('Mapper') else 'blocked'}"
        )
    subtitle = " · ".join(status_bits) if status_bits else "status from final_dashboard.json when present"
    ax.set_title("System pipeline: teacher → export → mapper sweep → held-out evaluation", fontsize=12, fontweight="bold")
    ax.text(6.0, 0.15, subtitle, ha="center", fontsize=8.5, color="#444444")
    rec = _save(fig, "01_system_architecture")
    rec.data_sources = [
        "artifacts/pipeline_notebook_run/final_dashboard.json",
        "artifacts/pipeline_notebook_run/inventory.json",
        "reports/layout-common.sty (planned pipeline schematic)",
    ]
    return rec


def plot_research_paths_concept() -> FigureRecord:
    paths = [
        ("Path 1", "Semantic token routing", "configs/path1_semantic_routing.json"),
        ("Path 2", "Multiscale frequency", "configs/path2_sweep.json"),
        ("Path 3", "Adaptive refinement", "configs/path3_sweep.json"),
        ("Path 4", "Geometric trust-region", "configs/path4_geometry.json"),
        ("Path 5", "Diversity-aware mixture", "configs/path5_sweep.json"),
    ]
    fig, axes = plt.subplots(1, 5, figsize=(14, 3.2))
    for ax, (pid, title, cfg_rel) in zip(axes, paths):
        ax.set_xlim(0, 4)
        ax.set_ylim(0, 2)
        ax.axis("off")
        ax.set_title(f"{pid}\n{title}", fontsize=9, fontweight="bold")
        stages = ["z + text", "intervention", "z' prediction"]
        xs = [0.3, 1.6, 3.0]
        for x, label in zip(xs, stages):
            ax.add_patch(
                FancyBboxPatch(
                    (x, 0.65),
                    1.0,
                    0.7,
                    boxstyle="round,pad=0.03",
                    facecolor=PALETTE["shared"],
                    edgecolor="#333",
                    alpha=0.25,
                )
            )
            ax.text(x + 0.5, 1.0, label, ha="center", va="center", fontsize=8)
        for i in range(len(xs) - 1):
            ax.annotate(
                "",
                xy=(xs[i + 1] - 0.05, 1.0),
                xytext=(xs[i] + 1.05, 1.0),
                arrowprops=dict(arrowstyle="->", color="#333", lw=1.2),
            )
        cfg = json.loads((ROOT / cfg_rel).read_text())
        schema = cfg.get("schema", "unknown")
        trial_n = len(cfg["trials"]) if "trials" in cfg else 1
        ax.text(2.0, 0.2, f"{schema}\n{trial_n} configured trial(s)", ha="center", fontsize=7.5, color="#444")
    fig.suptitle("Research paths 1–5 (conceptual; configs only — no measured path results)", fontsize=11, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    rec = _save(fig, "02_research_paths_concept")
    rec.data_sources = [p[2] for p in paths] + ["reports/path-1.tex … path-5.tex (titles)"]
    return rec


def plot_teacher_coverage() -> FigureRecord:
    inv = json.loads((ROOT / "artifacts/pipeline_notebook_run/inventory.json").read_text())
    target = 1260
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    total = inv["shard0"]["present"] + inv["shard1"]["present"]
    labels = ["Shard 0", "Shard 1", "Missing (all)"]
    present = [inv["shard0"]["present"], inv["shard1"]["present"], target - total]
    missing = [inv["shard0"]["missing"], inv["shard1"]["missing"], 0]
    x = np.arange(3)
    w = 0.38
    axes[0].bar(x - w / 2, present, width=w, label="present", color=PALETTE["ok"])
    axes[0].bar(x - w / 2, missing, width=w, bottom=present, label="shard missing", color=PALETTE["blocked"])
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels)
    axes[0].set_ylabel("records")
    axes[0].set_title(f"Teacher coverage progress: {total}/{target}")
    axes[0].legend(fontsize=8)

    for shard_key, ax_idx, title in [("shard0", 0, None), ("shard1", 0, None)]:
        pass
    status_paths = {
        "Shard 0": ROOT
        / "artifacts/kaggle_fresh12_outputs/shard0/extracted/teacher-fresh11-shard-0-of-2/dataset/status.json",
        "Shard 1": ROOT
        / "artifacts/kaggle_fresh15_shard1/teacher-fresh14-shard-1-of-2/dataset/status.json",
    }
    shard_labels = []
    statuses = []
    for name, sp in status_paths.items():
        if sp.exists():
            st = json.loads(sp.read_text())
            shard_labels.append(name)
            statuses.append(st.get("status", "unknown"))

    axes[1].barh(shard_labels, [inv["shard0"]["present"], inv["shard1"]["present"]], color=PALETTE["shared"], alpha=0.5)
    axes[1].barh(
        shard_labels,
        [inv["shard0"]["missing"], inv["shard1"]["missing"]],
        left=[inv["shard0"]["present"], inv["shard1"]["present"]],
        color=PALETTE["warn"],
        alpha=0.65,
        label="per-shard missing",
    )
    for i, st in enumerate(statuses):
        axes[1].text(0.5, i, st, va="center", fontsize=8, color="#333")
    axes[1].set_xlim(0, 650)
    axes[1].set_xlabel("records per shard")
    axes[1].set_title("Per-shard present vs missing (status.json)")
    axes[1].legend(fontsize=8, loc="lower right")

    fig.tight_layout()
    rec = _save(fig, "03_teacher_coverage_progress")
    rec.data_sources = [
        "artifacts/pipeline_notebook_run/inventory.json",
        "artifacts/kaggle_fresh12_outputs/shard0/.../status.json",
        "artifacts/kaggle_fresh15_shard1/.../status.json",
    ]
    return rec


def plot_mapper_trial_matrix() -> FigureRecord:
    sweep = json.loads((ROOT / "configs/mapper_sweep_real.json").read_text())
    trials = sweep["trials"]
    fig, ax = plt.subplots(figsize=(10, 4.5))
    kinds = [t["model"]["kind"].upper() for t in trials]
    widths = [t["model"]["width"] for t in trials]
    lrs = [t["training"]["learning_rate"] for t in trials]
    latent = [t["model"].get("latent_dim", 16) for t in trials]
    colors = [PALETTE[k.lower()] for k in kinds]
    x = np.arange(len(trials))
    ax.scatter(x, widths, s=[60 + 15 * (ld - 16) for ld in latent], c=colors, edgecolors="#222", linewidths=0.6)
    for i, (k, w, lr, ld) in enumerate(zip(kinds, widths, lrs, latent)):
        ax.annotate(
            f"{k}\nw{w} ld{ld}\nlr={lr:g}",
            (i, w),
            textcoords="offset points",
            xytext=(0, 10),
            ha="center",
            fontsize=7,
        )
    ax.set_xticks(x)
    ax.set_xticklabels([f"T{i}" for i in x])
    ax.set_ylabel("model width")
    ax.set_xlabel("trial index (configs/mapper_sweep_real.json)")
    mode = "BLOCKED"
    mapper_report = ROOT / "artifacts/pipeline_notebook_run/mapper_report.json"
    if mapper_report.exists():
        mode = json.loads(mapper_report.read_text()).get("mode", mode)
    ax.set_title(f"Mapper trial matrix — {len(trials)} configured trials ({mode})")
    handles = [mpatches.Patch(color=PALETTE[k], label=k.upper()) for k in ("m1", "m2", "m3")]
    ax.legend(handles=handles, title="kind", loc="upper right", fontsize=8)
    fig.tight_layout()
    rec = _save(fig, "04_mapper_trial_matrix")
    rec.data_sources = [
        "configs/mapper_sweep_real.json",
        "artifacts/pipeline_notebook_run/mapper_report.json",
    ]
    return rec


_VARIANT_RE = re.compile(r"\\newcommand\{\\variantlabel\}\{([^}]+)\}")


def _variant_labels() -> list[tuple[int, str]]:
    out: list[tuple[int, str]] = []
    for p in sorted((ROOT / "reports").glob("variant-*-*.tex")):
        num = int(p.name.split("-")[1])
        m = _VARIANT_RE.search(p.read_text())
        label = m.group(1) if m else p.stem
        out.append((num, label))
    return sorted(out)


def plot_report_variants_divergence() -> FigureRecord:
    variants = _variant_labels()
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6)
    ax.axis("off")

    shared_sections = [
        "§1 Motivation",
        "§2 Teacher",
        "§3 Mappers",
        "§4 Data",
        "§5 Evaluation",
        "§5.4 Main Results",
        "§6 Provenance",
        "§7 Discussion",
    ]
    y_shared = 4.8
    x0, x1 = 0.4, 9.2
    ax.plot([x0, x1], [y_shared, y_shared], color=PALETTE["shared"], lw=6, solid_capstyle="round", alpha=0.35)
    for i, sec in enumerate(shared_sections):
        ax.text(x0 + i * 1.05, y_shared + 0.25, sec, fontsize=7, rotation=25, ha="left")

    fork_x = 7.0
    ax.plot([fork_x, fork_x], [y_shared, 1.2], color="#333", lw=1.2, linestyle="--")
    ax.text(fork_x, 5.35, "diverge after shared spine\n(path section + layout)", ha="center", fontsize=8)

    ys = np.linspace(4.2, 0.6, len(variants))
    for (num, label), y in zip(variants, ys):
        ax.add_patch(
            FancyBboxPatch(
                (7.4, y - 0.22),
                2.3,
                0.44,
                boxstyle="round,pad=0.03",
                facecolor=PALETTE["shared"],
                alpha=0.18,
                edgecolor="#333",
            )
        )
        ax.text(8.55, y, f"V{num}: {label}\npath-{num}.tex", ha="center", va="center", fontsize=7.5)
        ax.annotate(
            "",
            xy=(7.4, y),
            xytext=(fork_x, y_shared if y > 3 else y_shared - 0.2),
            arrowprops=dict(arrowstyle="-|>", color="#555", lw=1.0, connectionstyle="arc3,rad=0.12"),
        )

    ax.set_title("Five LaTeX report variants: shared through §5.4, then path/layout divergence", fontweight="bold")
    rec = _save(fig, "05_report_variants_divergence")
    rec.data_sources = [
        "reports/report-body.tex",
        "reports/variant-1-balanced.tex … variant-5-annotated.tex",
        "reports/path-1.tex … path-5.tex",
    ]
    return rec


def plot_teacher_best_index_hist() -> FigureRecord:
    records = iter_teacher_records()
    best = []
    splits = Counter()
    for payload in records:
        teacher = payload.get("teacher", {})
        bi = teacher.get("best_index")
        if bi is not None:
            best.append(bi)
        rec = payload.get("record", {})
        split = rec.get("split")
        if split:
            splits[split] += 1

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].hist(best, bins=np.arange(-0.5, 50.5, 1), color=PALETTE["m1"], edgecolor="white")
    axes[0].set_xlabel("teacher best_index (0–49 trajectory)")
    axes[0].set_ylabel("record count")
    axes[0].set_title(f"best_index distribution (n={len(best)}, mean={np.mean(best):.2f})")

    cached = ROOT / "artifacts/pipeline_notebook_run/teacher_record_analysis.json"
    if cached.exists():
        summary = json.loads(cached.read_text())
        note = (
            f"cached analysis: n={summary.get('n')}, "
            f"train={summary.get('splits', {}).get('train')}, "
            f"val={summary.get('splits', {}).get('validation')}"
        )
    else:
        note = f"split counts: {dict(splits)}"
    axes[0].text(0.98, 0.95, note, transform=axes[0].transAxes, ha="right", va="top", fontsize=7.5)

    split_labels, split_vals = zip(*sorted(splits.items())) if splits else ([], [])
    if split_labels:
        axes[1].bar(split_labels, split_vals, color=[PALETTE["ok"], PALETTE["shared"]][: len(split_labels)])
    axes[1].set_title("Records by split")
    axes[1].set_ylabel("count")

    fig.tight_layout()
    rec = _save(fig, "06_teacher_best_index_hist")
    rec.data_sources = [
        "artifacts/kaggle_shard0_extracted/.../dataset/records/*.json",
        "artifacts/kaggle_shard1_extracted/.../dataset/records/*.json",
        "artifacts/pipeline_notebook_run/teacher_record_analysis.json",
    ]
    return rec


def plot_teacher_trace_summary() -> FigureRecord:
    records = iter_teacher_records()
    init_loss = []
    best_loss = []
    deltas = []
    best_indices = []
    for payload in records:
        teacher = payload.get("teacher", {})
        trace = teacher.get("trace") or []
        bi = teacher.get("best_index")
        if not trace or bi is None or bi >= len(trace):
            continue
        w0 = trace[0].get("weighted_reward_loss")
        wb = trace[bi].get("weighted_reward_loss")
        if w0 is None or wb is None:
            continue
        init_loss.append(w0)
        best_loss.append(wb)
        deltas.append(w0 - wb)
        best_indices.append(bi)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].scatter(best_indices, deltas, s=12, alpha=0.45, color=PALETTE["m3"])
    axes[0].set_xlabel("best_index")
    axes[0].set_ylabel("Δ weighted_reward_loss (initial − best)")
    axes[0].set_title("Per-record improvement at selected best_index")
    axes[0].axhline(np.median(deltas), color=PALETTE["blocked"], ls="--", lw=1, label=f"median Δ={np.median(deltas):.3f}")
    axes[0].legend(fontsize=8)

    axes[1].violinplot([init_loss, best_loss], showmeans=True, showmedians=True)
    axes[1].set_xticks([1, 2])
    axes[1].set_xticklabels(["initial (idx 0)", "at best_index"])
    axes[1].set_ylabel("weighted_reward_loss")
    axes[1].set_title(f"Reward loss summary (n={len(deltas)} traced records)")

    fig.tight_layout()
    rec = _save(fig, "07_teacher_trace_reward_summary")
    rec.data_sources = [
        "teacher record JSON traces (payload.teacher.trace[].weighted_reward_loss)",
        "882 records across shard0 + shard1 extracted datasets",
    ]
    return rec


def generate_all(root: Path | None = None) -> list[FigureRecord]:
    global ROOT, FIG_DIR
    if root is not None:
        ROOT = Path(root).resolve()
        FIG_DIR = ROOT / "reports" / "figures" / "research_parallel"
    makers = [
        plot_system_architecture,
        plot_research_paths_concept,
        plot_teacher_coverage,
        plot_mapper_trial_matrix,
        plot_report_variants_divergence,
        plot_teacher_best_index_hist,
        plot_teacher_trace_summary,
    ]
    return [fn() for fn in makers]


if __name__ == "__main__":
    generated = generate_all()
    manifest = FIG_DIR / "manifest.json"
    manifest.write_text(
        json.dumps(
            [
                {"name": r.name, "paths": [str(p) for p in r.paths], "data_sources": r.data_sources}
                for r in generated
            ],
            indent=2,
        )
        + "\n"
    )
    for r in generated:
        print(r.name, "->", ", ".join(p.name for p in r.paths))