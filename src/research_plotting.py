"""Shared, report-neutral visual theme and vector figures.

Run ``python -m src.research_plotting --output-dir reports/figures`` to
regenerate planned method schematics and isolated follow-on placeholders. They
are conceptual designs, not evidence of a completed run. Use ``plot_metric``
only with caller-supplied observations, their status, and a source reference;
the plotting layer does not establish the authenticity of those inputs.

VQA figures use the official adapter's 0--1 score scale. Other comparable
metrics require one explicit, shared axis range; choose it from the complete
comparison, not separately for each panel. Intervals are optional caller-supplied
bounds; no uncertainty, missing values, or results are manufactured here.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import math
from pathlib import Path
from typing import Mapping, Sequence

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

# Colorblind-conscious colors, with labels and marker shapes as redundant cues.
COLORS = {
    "random": "#4D4D4D", "teacher": "#0072B2", "m1": "#D55E00",
    "m2": "#009E73", "m3": "#CC79A7", "neutral": "#40546B",
}
MARKERS = {"random": "o", "teacher": "s", "m1": "^", "m2": "D", "m3": "P"}
METHODS = ("random", "teacher", "m1", "m2", "m3")
M3_SWEEP = ("m3_1", "m3_2", "m3_4", "m3_8")
PLOT_METHODS = METHODS + M3_SWEEP
for _name in M3_SWEEP:
    COLORS[_name] = COLORS["m3"]
    MARKERS[_name] = MARKERS["m3"]
METHOD_LABELS = {
    "random": "Random noise", "teacher": "ReNO teacher", "m1": "M1 · residual CNN",
    "m2": "M2 · conditional VAE", "m3": "M3 · conditional diffusion",
    **{name: f"M3 · {name[3:]} step(s)" for name in M3_SWEEP},
}
THEME = {
    "font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 11,
    "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#40546B", "text.color": "#243448",
    "axes.labelcolor": "#243448", "xtick.color": "#243448", "ytick.color": "#243448",
    "grid.color": "#D9E0E7", "grid.linewidth": 0.6, "svg.fonttype": "none",
    "pdf.fonttype": 42, "savefig.facecolor": "white",
}


@dataclass(frozen=True)
class Metric:
    """Explicit title, units, and a single common range for comparable panels."""
    label: str
    limits: tuple[float, float]


VQA = Metric("Official BLIP-VQA score (unitless)", (0.0, 1.0))


def _finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _limits(metric):
    if not isinstance(metric, Metric) or not metric.label.strip() or len(metric.limits) != 2:
        raise ValueError("metric must have a label and two limits")
    lo, hi = metric.limits
    if not _finite(lo) or not _finite(hi) or lo >= hi:
        raise ValueError("metric limits must be finite and increasing")
    return lo, hi


def plot_metric(values: Mapping[str, float], *, metric: Metric, status: str,
                source: str, intervals: Mapping[str, Sequence[float]] | None = None,
                interval_label: str | None = None, title: str = "Method comparison"):
    """Plot supplied method-level observations without calculating statistics.

    ``status`` must be synthetic, preliminary, or final. ``source`` must name
    the input artifact (and should include a digest). Optional intervals are
    explicit lower/upper bounds; their meaning must be supplied as a label.
    Missing methods are not imputed. Caller owns aggregation, provenance and
    statistical validity. VQA scores or other data must not be derived here.
    """
    lo, hi = _limits(metric)
    if status not in {"synthetic", "preliminary", "final"}:
        raise ValueError("status must be synthetic, preliminary, or final")
    if not isinstance(source, str) or not source.strip():
        raise ValueError("source artifact is required")
    if not values or any(k not in PLOT_METHODS for k in values):
        raise ValueError("values must contain known methods")
    if any(not _finite(v) or not lo <= v <= hi for v in values.values()):
        raise ValueError("values must be finite and inside the shared range")
    if intervals is not None:
        if not isinstance(interval_label, str) or not interval_label.strip():
            raise ValueError("interval meaning is required")
        if set(intervals) != set(values):
            raise ValueError("provide bounds for exactly the displayed values")
        for method, bounds in intervals.items():
            if len(bounds) != 2 or not all(_finite(x) for x in bounds):
                raise ValueError("interval bounds must be finite pairs")
            # Bounds need not contain the point (e.g. percentile intervals).
            if not lo <= bounds[0] <= bounds[1] <= hi:
                raise ValueError(f"interval for {method} outside shared range")
    elif interval_label is not None:
        raise ValueError("interval label requires intervals")

    with mpl.rc_context(THEME):
        fig, ax = plt.subplots(figsize=(7.3, 3.8))
        fig.subplots_adjust(left=.29, right=.96, bottom=.26, top=.84)
        ax.set_axisbelow(True)
        ax.grid(axis="x")
        ordered = [m for m in PLOT_METHODS if m in values]
        for i, method in enumerate(ordered):
            if intervals is not None:
                left, right = intervals[method]
                ax.hlines(i, left, right, color=COLORS[method], linewidth=1.5)
                ax.vlines((left, right), i - .09, i + .09, color=COLORS[method], linewidth=1.2)
            ax.scatter(values[method], i, marker=MARKERS[method], s=48,
                       color=COLORS[method], zorder=3)
        ax.set_yticks(range(len(ordered)), [METHOD_LABELS[m] for m in ordered])
        ax.invert_yaxis()
        ax.set_xlim(lo, hi)
        ax.set_xlabel(metric.label)
        ax.set_title(f"{title}  |  {status.upper()}", loc="left", fontweight="bold")
        note = f"Source: {source}"
        if intervals is not None:
            note += f" · Intervals: {interval_label}"
        fig.text(.02, .01, note, fontsize=7, color=COLORS["neutral"], wrap=True)
        if status == "synthetic":
            ax.text(.5, .5, "SYNTHETIC — NOT RESEARCH RESULTS", transform=ax.transAxes,
                    ha="center", va="center", fontsize=12, color="#777777", alpha=.3,
                    rotation=15, fontweight="bold")
        return fig, ax


def _box(ax, x, y, text, color, width=2.05):
    rect = FancyBboxPatch((x, y), width, .8, boxstyle="round,pad=0.04,rounding_size=0.12",
                          facecolor="white", edgecolor=color, linewidth=1.4)
    ax.add_patch(rect)
    ax.text(x + width / 2, y + .4, text, ha="center", va="center", fontsize=8.5, color="#243448")


def _arrow(ax, x1, y1, x2, y2):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>",
                                 mutation_scale=11, color=COLORS["neutral"], linewidth=1.1))


def method_diagram(method: str):
    """Illustrate the five mandatory evaluation pathways, not executed results."""
    if method not in METHODS:
        raise ValueError("unknown method")
    details = {
        "random": "Identity\n(no correction)",
        "teacher": "ReNO teacher\noptimized latent",
        "m1": "M1 residual CNN\npredict correction",
        "m2": "M2 conditional VAE\nstandard-normal prior draw",
        "m3": "M3 conditional diffusion\nseeded reverse sampling",
    }
    with mpl.rc_context(THEME):
        fig, ax = plt.subplots(figsize=(10, 2.8))
        fig.subplots_adjust(left=.03, right=.98, bottom=.26, top=.77)
        ax.set_xlim(0, 10.8); ax.set_ylim(0, 1.5); ax.axis("off")
        boxes = [(0, "Matched prompt p\ninitial latent z"), (2.8, details[method]),
                 (5.6, "Frozen SD-Turbo\ngenerator G"), (8.4, "Image evaluation\nand timing")]
        for x, text in boxes:
            _box(ax, x, .35, text, COLORS[method])
        for x in (2.05, 4.85, 7.65):
            _arrow(ax, x, .75, x + .7, .75)
        fig.suptitle(f"PLANNED PATH · {METHOD_LABELS[method]}", x=.03, ha="left",
                     fontweight="bold", color=COLORS[method], fontsize=11)
        fig.text(.03, .08, "Conceptual only; matched prompt also conditions the generator. "
                 "No empirical outcome is depicted.", fontsize=8, color=COLORS["neutral"])
        return fig


def follow_on_diagram(number: int):
    """Neutral placeholder; five follow-on ideas have not been specified here."""
    if type(number) is not int or not 1 <= number <= 5:
        raise ValueError("follow-on number must be 1–5")
    color = COLORS["neutral"]
    with mpl.rc_context(THEME):
        fig, ax = plt.subplots(figsize=(10, 2.8))
        fig.subplots_adjust(left=.03, right=.98, bottom=.25, top=.76)
        ax.set_xlim(0, 10.8); ax.set_ylim(0, 1.5); ax.axis("off")
        boxes = [(0, "Independent ideation\nnot yet specified"),
                 (2.8, "Design and approvals\npending"),
                 (5.6, "Experiment and audit\npending"),
                 (8.4, "Acceptance review\npending")]
        for x, text in boxes:
            _box(ax, x, .35, text, color)
        for x in (2.05, 4.85, 7.65):
            _arrow(ax, x, .75, x + .7, .75)
        fig.suptitle(f"FOLLOW-ON {number} · PLANNED PLACEHOLDER", x=.03, ha="left",
                     fontweight="bold", color=color, fontsize=11)
        fig.text(.03, .08, "No idea, execution, result, or acceptance is asserted. "
                 "Synthesis follows completion of all five isolated runs.", fontsize=8, color=COLORS["neutral"])
        return fig


def research_path_diagram(number: int):
    """Conceptual Section 8 interventions; not independent follow-on results."""
    paths = {
        1: ('Prompt tokens + noise', 'Cross-attention\nrouting', 'Residual mapper', 'Paired evaluation'),
        2: ('Prompt + noise', 'Coarse / detail\nfrequency branches', 'Merged residual', 'Paired evaluation'),
        3: ('Prompt + noise', 'Shared refinement\nup to 4 steps', 'Adaptive stopping', 'Quality vs. cost'),
        4: ('Prompt + noise', 'Predicted residual', 'Bounded correction\nand geometry loss', 'Geometry + quality'),
        5: ('Prompt + noise', 'Stochastic mixture\nof corrections', 'Validation-chosen\nselection policy', 'Quality + diversity'),
    }
    if type(number) is not int or number not in paths:
        raise ValueError('research path must be 1–5')
    color = COLORS['neutral']
    with mpl.rc_context(THEME):
        fig, ax = plt.subplots(figsize=(10, 2.8))
        fig.subplots_adjust(left=.03, right=.98, bottom=.25, top=.76)
        ax.set_xlim(0, 10.8); ax.set_ylim(0, 1.5); ax.axis('off')
        for x, text in zip((0, 2.8, 5.6, 8.4), paths[number]):
            _box(ax, x, .35, text, color)
        for x in (2.05, 4.85, 7.65):
            _arrow(ax, x, .75, x + .7, .75)
        fig.suptitle(f'SECTION 8 · RESEARCH PATH {number} · PROPOSED', x=.03, ha='left',
                     fontweight='bold', color=color, fontsize=11)
        fig.text(.03, .08, 'Conceptual architecture and planned evaluation; no experimental result.', fontsize=8, color=color)
        return fig


def save_vector(fig, stem: Path):
    """Write both vector formats; the caller controls the output location."""
    stem = Path(stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    with mpl.rc_context(THEME):
        for suffix in ("svg", "pdf"):
            fig.savefig(stem.with_suffix(f".{suffix}"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--synthetic-smoke", action="store_true",
                        help="also render explicitly synthetic, manufactured test values")
    args = parser.parse_args()
    for method in METHODS:
        fig = method_diagram(method)
        save_vector(fig, args.output_dir / f"planned_method_{method}")
        plt.close(fig)
    for number in range(1, 6):
        fig = follow_on_diagram(number)
        save_vector(fig, args.output_dir / f"planned_follow_on_{number}")
        plt.close(fig)
        fig = research_path_diagram(number)
        save_vector(fig, args.output_dir / f"research_path_{number}")
        plt.close(fig)
    if args.synthetic_smoke:
        fig, _ = plot_metric({"random": .2, "teacher": .7, "m1": .4, "m2": .5, "m3": .6},
                             metric=VQA, status="synthetic",
                             source="src/research_plotting.py: manufactured smoke values",
                             title="Synthetic plotting smoke test")
        save_vector(fig, args.output_dir / "synthetic_smoke_vqa")
        plt.close(fig)


if __name__ == "__main__":
    main()
