"""Plot plumbing tests use manufactured values, never study observations."""
import subprocess
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pytest

from src import research_plotting as plotting


def test_synthetic_plot_labels_range_source_and_intervals():
    fig, ax = plotting.plot_metric(
        {"m1": .4, "teacher": .6}, metric=plotting.VQA,
        status="synthetic", source="fixture.json (manufactured)",
        intervals={"m1": (.3, .5), "teacher": (.5, .7)},
        interval_label="synthetic bounds", title="Smoke test")
    try:
        assert ax.get_xlim() == (0., 1.)
        assert "SYNTHETIC" in ax.get_title(loc="left")
        assert "NOT RESEARCH RESULTS" in ax.texts[0].get_text()
        assert "fixture.json" in fig.texts[0].get_text()
        assert "synthetic bounds" in fig.texts[0].get_text()
        assert [t.get_text() for t in ax.get_yticklabels()] == [
            plotting.METHOD_LABELS["teacher"], plotting.METHOD_LABELS["m1"]]
    finally:
        plt.close(fig)


def test_comparable_panels_keep_explicit_range_and_theme_unchanged():
    old = matplotlib.rcParams["font.family"][:]
    figures = []
    try:
        for value in (.05, .95):
            fig, ax = plotting.plot_metric({"m1": value}, metric=plotting.VQA,
                                            status="synthetic", source="fixture")
            figures.append(fig)
            assert ax.get_xlim() == (0., 1.)
        assert matplotlib.rcParams["font.family"] == old
    finally:
        for fig in figures:
            plt.close(fig)


@pytest.mark.parametrize("changes", [
    {"status": "planned"}, {"source": ""}, {"values": {"m1": float('nan')}},
    {"values": {"m1": 1.1}}, {"values": {"unknown": .5}},
    {"metric": plotting.Metric("latency (s)", (1., 1.))},
    {"intervals": {"m1": (.2, .8)}},
    {"intervals": {"m1": (.2, 1.1)}, "interval_label": "bounds"},
    {"intervals": {"teacher": (.2, .8)}, "interval_label": "bounds"},
    {"interval_label": "unprovided bounds"},
])
def test_invalid_or_untraceable_inputs_rejected(changes):
    kwargs = {"values": {"m1": .5}, "metric": plotting.VQA,
              "status": "synthetic", "source": "fixture"}
    kwargs.update(changes)
    with pytest.raises(ValueError):
        plotting.plot_metric(**kwargs)


def test_percentile_interval_may_exclude_point():
    fig, _ = plotting.plot_metric({"m1": .5}, metric=plotting.VQA,
        status="synthetic", source="fixture", intervals={"m1": (.6, .7)},
        interval_label="synthetic percentile interval")
    plt.close(fig)


def test_m3_sweep_labels_are_supported():
    fig, ax = plotting.plot_metric({"m3_1": .2, "m3_8": .4}, metric=plotting.VQA,
                                   status="synthetic", source="fixture")
    try:
        assert [t.get_text() for t in ax.get_yticklabels()] == ["M3 · 1 step(s)", "M3 · 8 step(s)"]
    finally:
        plt.close(fig)


def test_schematics_are_explicitly_planned():
    for method in plotting.METHODS:
        fig = plotting.method_diagram(method)
        assert "PLANNED" in fig._suptitle.get_text()
        assert "No empirical outcome" in fig.texts[-1].get_text()
        plt.close(fig)
    for number in range(1, 6):
        fig = plotting.follow_on_diagram(number)
        assert "PLACEHOLDER" in fig._suptitle.get_text()
        assert "No idea, execution, result" in fig.texts[-1].get_text()
        plt.close(fig)
    with pytest.raises(ValueError):
        plotting.follow_on_diagram(0)


def test_cli_creates_vector_figures(tmp_path):
    subprocess.run([sys.executable, "-m", "src.research_plotting", "--output-dir", str(tmp_path)], check=True)
    stems = [f"planned_method_{m}" for m in plotting.METHODS] + [f"planned_follow_on_{i}" for i in range(1, 6)]
    for stem in stems:
        svg = (tmp_path / f"{stem}.svg").read_text(encoding="utf-8")
        pdf = (tmp_path / f"{stem}.pdf").read_bytes()
        assert "<svg" in svg and "PLANNED" in svg
        assert pdf.startswith(b"%PDF-")
