"""Synthetic CPU checks only; no research data, VQA scores or FID."""
import copy
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from paired_evaluation import (Pair, category_balanced_means, latent_metrics,
                               paired_bootstrap, per_prompt_means, validate_join)


@pytest.fixture
def dataset():
    # Unequal prompt and seed counts ensure each averaging level is tested.
    pairs = [Pair("a", "1", "color", "ga"), Pair("a", "2", "color", "ga"),
             Pair("b", "3", "color", "gb"), Pair("c", "4", "shape", "gc")]
    base = {("a", "1"): 0, ("a", "2"): 2, ("b", "3"): 3, ("c", "4"): 5}
    rows = [{"prompt_id": p.prompt_id, "seed": p.seed, "category": p.category,
             "group_id": p.group_id, "method": m, "value": base[(p.prompt_id, p.seed)] + v}
            for p in pairs for m, v in [("random", 0), ("student", 1), ("teacher", 2)]]
    return pairs, rows


def test_complete_join_and_prompt_category_averages(dataset):
    pairs, rows = dataset
    methods = ["random", "student", "teacher"]
    assert len(validate_join(rows, pairs, methods)) == 12
    prompts = {(r['method'], r['prompt_id']): r for r in per_prompt_means(rows, pairs, methods)}
    assert prompts[("random", "a")]["value"] == 1
    assert prompts[("random", "a")]["n_seeds"] == 2
    means = category_balanced_means(rows, pairs, methods)
    assert means["random"]["by_category"] == {"color": 2, "shape": 5}
    assert means["random"]["overall"] == 3.5
    assert means["student"]["overall"] == 4.5


@pytest.mark.parametrize("change,match", [
    ("duplicate", "duplicate row"), ("missing", "incomplete join"),
    ("missing_all", "incomplete join"), ("extra_pair", "unexpected row"),
    ("extra_method", "unexpected row"), ("wrong_category", "metadata mismatch"),
    ("wrong_group", "metadata mismatch"), ("nonfinite", "finite"),
    ("bad_seed", "seed"), ("missing_field", "missing row field"),
])
def test_strict_row_validation(dataset, change, match):
    pairs, rows = dataset
    rows = copy.deepcopy(rows)
    if change == "duplicate": rows.append(copy.deepcopy(rows[0]))
    if change == "missing": rows.pop()
    if change == "missing_all": rows = [r for r in rows if r["prompt_id"] != "c"]
    if change == "extra_pair": rows[0]["seed"] = "999"
    if change == "extra_method": rows[0]["method"] = "other"
    if change == "wrong_category": rows[0]["category"] = "texture"
    if change == "wrong_group": rows[0]["group_id"] = "bad"
    if change == "nonfinite": rows[0]["value"] = float("nan")
    if change == "bad_seed": rows[0]["seed"] = "01"
    if change == "missing_field": del rows[0]["value"]
    with pytest.raises(ValueError, match=match):
        validate_join(rows, pairs, ["random", "student", "teacher"])


def test_manifest_validation(dataset):
    pairs, rows = dataset
    methods = ["random", "student", "teacher"]
    with pytest.raises(ValueError, match="duplicate manifest"):
        validate_join(rows, pairs + [pairs[0]], methods)
    with pytest.raises(ValueError, match="consistent"):
        validate_join(rows, pairs + [Pair("a", "5", "shape", "ga")], methods)
    with pytest.raises(ValueError, match="span categories"):
        validate_join(rows, pairs + [Pair("new", "5", "shape", "ga")], methods)
    with pytest.raises(ValueError, match="unique"):
        validate_join(rows, pairs, ["random", "random"])
    with pytest.raises(ValueError, match="not be empty"):
        validate_join([], [], methods)


def test_latent_metrics_and_zero_policy():
    result = latent_metrics([0, 0], [1, 0], [0, 2], zero_norm_policy="undefined")
    assert result["mse"] == 2.5
    assert result["correction_cosine"] == 0
    assert not result["cosine_undefined"]
    assert latent_metrics([1, 1], [2, 1], [3, 1], zero_norm_policy="raise")["correction_cosine"] == 1
    assert latent_metrics([0], [1e-300], [-1e-300], zero_norm_policy="raise")["correction_cosine"] == -1
    result = latent_metrics([1, 1], [1, 1], [2, 1], zero_norm_policy="undefined")
    assert result["correction_cosine"] is None and result["cosine_undefined"]
    with pytest.raises(ValueError, match="zero norm"):
        latent_metrics([0], [1], [0], zero_norm_policy="raise")
    with pytest.raises(ValueError, match="zero_norm_policy"):
        latent_metrics([0], [1], [0], zero_norm_policy="zero")


@pytest.mark.parametrize("initial,predicted,teacher", [
    ([], [], []), ([0], [0, 1], [1]), ([0], [float('inf')], [0]),
    ([0], [True], [0]), ([0], [1 + 2j], [0]), ([0], [1e308], [-1e308]),
])
def test_latent_invalid(initial, predicted, teacher):
    with pytest.raises(ValueError):
        latent_metrics(initial, predicted, teacher, zero_norm_policy="undefined")


def test_bootstrap_is_paired_reproducible_and_order_invariant(dataset):
    pairs, rows = dataset
    kwargs = dict(methods=["random", "student", "teacher"], baseline="random", teacher="teacher",
                  recovery_threshold=0.25, seed=42, n_resamples=200)
    result = paired_bootstrap(rows, pairs, **kwargs)
    assert result == paired_bootstrap(rows[::-1], pairs[::-1], **kwargs)
    student = result["comparisons"]["student"]
    assert student["difference"] == 1 and student["difference_ci"] == [1, 1]
    assert student["recovery"]["percent"] == 50
    assert student["recovery"]["ci"] == [50, 50]
    assert student["recovery"]["invalid_resamples"] == 0
    assert result["metadata"]["group_counts"] == {"color": 2, "shape": 1}
    assert result["metadata"]["numpy_version"] == np.__version__
    assert result["metadata"]["n_pairs"] == 4
    assert len(result["metadata"]["validated_rows_sha256"]) == 64


def test_group_bootstrap_keeps_related_prompts_together():
    pairs = [Pair("a", "1", "color", "g1"), Pair("b", "1", "color", "g1"),
             Pair("c", "1", "color", "g2"), Pair("d", "1", "color", "g2")]
    diffs = {"a": -10, "b": 10, "c": -20, "d": 20}
    rows = [{"prompt_id": p.prompt_id, "seed": p.seed, "category": p.category,
             "group_id": p.group_id, "method": m, "value": v}
            for p in pairs for m, v in [("random", 0), ("student", diffs[p.prompt_id])]]
    result = paired_bootstrap(rows, pairs, methods=["random", "student"], baseline="random", seed=7, n_resamples=100)
    assert result["comparisons"]["student"]["difference_ci"] == [0, 0]


def test_recovery_gate_and_bootstrap_uncertainty(dataset):
    pairs, rows = dataset
    kwargs = dict(methods=["random", "student", "teacher"], baseline="random", teacher="teacher",
                  seed=1, n_resamples=300)
    with pytest.raises(ValueError, match="explicit positive"):
        paired_bootstrap(rows, pairs, **kwargs)
    for bad in [0, -1, float("nan")]:
        with pytest.raises(ValueError):
            paired_bootstrap(rows, pairs, recovery_threshold=bad, **kwargs)
    res = paired_bootstrap(rows, pairs, recovery_threshold=2, **kwargs)
    rec = res["comparisons"]["student"]["recovery"]
    assert rec["denominator"] == 2 and rec["percent"] is None and rec["ci"] is None
    assert rec["status"] == "below_threshold"
    for row in rows:
        if row["method"] == "teacher" and row["prompt_id"] == "b":
            row["value"] -= 3
    res = paired_bootstrap(rows, pairs, recovery_threshold=1, **kwargs)
    rec = res["comparisons"]["student"]["recovery"]
    assert rec["percent"] is not None and rec["ci"] is None
    assert rec["invalid_resamples"] > 0 and rec["status"] == "unstable_bootstrap"


@pytest.mark.parametrize("adjustment,expected", [(3, 200), (-3, -100)])
def test_recovery_not_clipped(dataset, adjustment, expected):
    pairs, rows = dataset
    for row in rows:
        if row["method"] == "student": row["value"] += adjustment
    res = paired_bootstrap(rows, pairs, methods=["random", "student", "teacher"], baseline="random",
                           teacher="teacher", recovery_threshold=0.1, seed=2, n_resamples=20)
    assert res["comparisons"]["student"]["recovery"]["percent"] == expected


@pytest.mark.parametrize("kwargs", [
    {"seed": -1}, {"seed": True}, {"n_resamples": 0}, {"confidence": 1},
    {"baseline": "missing"}, {"teacher": "random", "recovery_threshold": 1},
    {"recovery_threshold": 1},
])
def test_bootstrap_parameter_validation(dataset, kwargs):
    pairs, rows = dataset
    params = dict(methods=["random", "student", "teacher"], baseline="random", seed=42, n_resamples=20)
    params.update(kwargs)
    with pytest.raises(ValueError):
        paired_bootstrap(rows, pairs, **params)
