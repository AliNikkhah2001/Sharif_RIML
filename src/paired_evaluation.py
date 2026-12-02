"""CPU-only primitives for matched prompt/seed evaluation; not a benchmark scorer.

Rows contain ``prompt_id``, canonical decimal-string ``seed``, ``method``,
``category``, ``group_id`` and a finite numeric ``value``. The caller supplies
an independent expected prompt/seed manifest to detect pairs missing for *all*
methods. Prompt IDs and group IDs must be globally unique/stable identifiers;
all members of a resampling group must belong to the same category.

The bootstrap samples whole groups independently within each category, averages
seeds within prompts, then prompts within category, and gives categories equal
weight. Intervals are exploratory percentile intervals, not a decision rule.
No evaluator, latent provenance, split integrity or metric direction is inferred.
Requires NumPy; record its version (included in bootstrap metadata). Locally
verified using Python 3.11.4, NumPy 2.4.6 and pytest 9.2.0; this is not a lockfile.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import hashlib
import json
from numbers import Real
import re
from typing import Iterable, Mapping

import numpy as np


@dataclass(frozen=True)
class Pair:
    """Manifest entry for an expected input; seed matches manifest decimal form."""
    prompt_id: str
    seed: str
    category: str
    group_id: str


def _text(value, label):
    if not isinstance(value, str) or not value.strip() or value != value.strip():
        raise ValueError(f"{label} must be a nonempty, trimmed string")
    return value


def _seed(value):
    if not isinstance(value, str) or re.fullmatch(r"0|[1-9][0-9]*", value) is None:
        raise ValueError("seed must be a canonical nonnegative decimal string")
    return value


def _number(value, label):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise ValueError(f"{label} must be a finite real number")
    value = float(value)
    if not np.isfinite(value):
        raise ValueError(f"{label} must be a finite real number")
    return value


def validate_join(rows: Iterable[Mapping], expected_pairs: Iterable[Pair],
                  methods: Iterable[str]):
    """Validate an exact, complete join; return sorted immutable-ready rows.

    Extra, duplicate or missing keys are errors, including pairs missing from
    every method. Category/group must agree with the manifest for each key.
    Completeness is relative to the supplied manifest, not the entire benchmark.
    """
    methods = tuple(methods)
    for method in methods:
        _text(method, "method")
    if not methods or len(set(methods)) != len(methods):
        raise ValueError("methods must be nonempty and unique")
    expected, prompt_meta, group_category = {}, {}, {}
    for pair in expected_pairs:
        if not isinstance(pair, Pair):
            raise ValueError("expected_pairs must contain Pair entries")
        pid = _text(pair.prompt_id, "prompt_id")
        seed = _seed(pair.seed)
        cat = _text(pair.category, "category")
        group = _text(pair.group_id, "group_id")
        key = (pid, seed)
        if key in expected:
            raise ValueError(f"duplicate manifest pair: {key}")
        if pid in prompt_meta and prompt_meta[pid] != (cat, group):
            raise ValueError("prompt category/group must be consistent")
        if group in group_category and group_category[group] != cat:
            raise ValueError("a resampling group cannot span categories")
        prompt_meta[pid] = (cat, group)
        group_category[group] = cat
        expected[key] = (cat, group)
    if not expected:
        raise ValueError("expected_pairs must not be empty")
    seen = {}
    for row in rows:
        if not isinstance(row, Mapping):
            raise ValueError("each row must be a mapping")
        try:
            pid = _text(row["prompt_id"], "prompt_id")
            seed = _seed(row["seed"])
            method = _text(row["method"], "method")
            cat = _text(row["category"], "category")
            group = _text(row["group_id"], "group_id")
            value = _number(row["value"], "value")
        except KeyError as exc:
            raise ValueError(f"missing row field: {exc.args[0]}") from exc
        pair_key, key = (pid, seed), (pid, seed, method)
        if pair_key not in expected or method not in methods:
            raise ValueError(f"unexpected row key: {key}")
        if expected[pair_key] != (cat, group):
            raise ValueError(f"manifest metadata mismatch: {key}")
        if key in seen:
            raise ValueError(f"duplicate row key: {key}")
        seen[key] = {"prompt_id": pid, "seed": seed, "method": method,
                     "category": cat, "group_id": group, "value": value}
    missing = {(p, s, m) for p, s in expected for m in methods} - seen.keys()
    if missing:
        raise ValueError(f"incomplete join: {len(missing)} missing rows; first {min(missing)}")
    return tuple(seen[key] for key in sorted(seen))


def _latent(value, label):
    try:
        array = np.asarray(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must be a CPU numeric array") from exc
    if array.size == 0 or array.dtype.kind not in "iuf":
        raise ValueError(f"{label} must be a nonempty real numeric array")
    array = array.astype(np.float64)
    if not np.isfinite(array).all():
        raise ValueError(f"{label} must contain only finite values")
    return array


def latent_metrics(initial, predicted, teacher, *, zero_norm_policy):
    """Per-example original-scale latent MSE and correction cosine.

    ``zero_norm_policy`` is required: ``'undefined'`` returns None and a flag
    when either correction is exactly zero; ``'raise'`` rejects that example.
    Undefined values must be counted/reported, not replaced by zero or silently
    removed from a complete paired comparison. Input arrays have no batch axis.
    """
    if zero_norm_policy not in ("undefined", "raise"):
        raise ValueError("zero_norm_policy must be 'undefined' or 'raise'")
    initial, predicted, teacher = (_latent(a, n) for a, n in
                                   ((initial, "initial"), (predicted, "predicted"), (teacher, "teacher")))
    if initial.shape != predicted.shape or initial.shape != teacher.shape:
        raise ValueError("latent shapes must match exactly")
    with np.errstate(over="ignore", invalid="ignore"):
        mse = float(np.mean(np.square(predicted - teacher)))
        pred_delta, teacher_delta = predicted - initial, teacher - initial
    if not np.isfinite(mse) or not np.isfinite(pred_delta).all() or not np.isfinite(teacher_delta).all():
        raise ValueError("latent metric overflow")
    # Scale before taking norms, avoiding false zero norms for tiny corrections.
    pred_scale, teacher_scale = np.max(np.abs(pred_delta)), np.max(np.abs(teacher_delta))
    undefined = pred_scale == 0 or teacher_scale == 0
    if undefined and zero_norm_policy == "raise":
        raise ValueError("correction cosine undefined for zero norm")
    if undefined:
        cosine = None
    else:
        pred_unit, teacher_unit = pred_delta / pred_scale, teacher_delta / teacher_scale
        pred_unit /= np.linalg.norm(pred_unit.ravel())
        teacher_unit /= np.linalg.norm(teacher_unit.ravel())
        cosine = float(np.dot(pred_unit.ravel(), teacher_unit.ravel()))
        cosine = float(np.clip(cosine, -1.0, 1.0))
    return {"mse": mse, "correction_cosine": cosine, "cosine_undefined": undefined,
            "zero_norm_policy": zero_norm_policy}


def per_prompt_means(rows, expected_pairs, methods):
    """Return per-method/prompt seed means, with category, group and seed count."""
    validated = validate_join(rows, expected_pairs, methods)
    grouped = defaultdict(list)
    for r in validated:
        grouped[(r["method"], r["prompt_id"], r["category"], r["group_id"])].append(r["value"])
    return tuple({"method": m, "prompt_id": p, "category": c, "group_id": g,
                  "value": float(np.mean(v)), "n_seeds": len(v)}
                 for (m, p, c, g), v in sorted(grouped.items()))


def category_balanced_means(rows, expected_pairs, methods):
    """Return category means of prompt means and equal-category overall means."""
    prompt = per_prompt_means(rows, expected_pairs, methods)
    categories = defaultdict(list)
    for r in prompt:
        categories[(r["method"], r["category"])].append(r["value"])
    result = {}
    for method in sorted({r["method"] for r in prompt}):
        by_category = {c: float(np.mean(v)) for (m, c), v in sorted(categories.items()) if m == method}
        result[method] = {"by_category": by_category, "overall": float(np.mean(list(by_category.values())))}
    return result


def paired_bootstrap(rows, expected_pairs, *, methods, baseline, seed, n_resamples,
                     confidence=0.95, teacher=None, recovery_threshold=None):
    """Group-stratified paired prompt bootstrap for differences and recovery.

    ``methods`` includes baseline and, when recovery is requested, teacher.
    The recovery threshold must be explicit and positive in the metric's units;
    teacher gain must be strictly greater than it. Recovery CIs are withheld if
    any resample fails this gate; gate failure counts are returned. This is not
    evidence that teacher improvement is reliably above the threshold. Results
    are deterministic for a fixed NumPy version and input; group/row ordering is
    canonicalized. No mapper/training-seed uncertainty is estimated.
    """
    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be an explicit nonnegative integer")
    if type(n_resamples) is not int or n_resamples < 1:
        raise ValueError("n_resamples must be a positive integer")
    confidence = _number(confidence, "confidence")
    if not 0 < confidence < 1:
        raise ValueError("confidence must lie strictly between zero and one")
    _text(baseline, "baseline")
    if teacher is not None:
        _text(teacher, "teacher")
    methods = tuple(methods)
    if baseline not in methods:
        raise ValueError("baseline must be in methods")
    if teacher is None and recovery_threshold is not None:
        raise ValueError("recovery threshold requires a teacher")
    if teacher is not None:
        if teacher not in methods or teacher == baseline:
            raise ValueError("teacher must be a distinct method")
        if recovery_threshold is None:
            raise ValueError("recovery requires an explicit positive threshold")
        recovery_threshold = _number(recovery_threshold, "recovery_threshold")
        if recovery_threshold <= 0:
            raise ValueError("recovery threshold must be positive")
    # Bind the output to exact keys, values and category/group assignments without
    # copying raw prompt text or input arrays into the returned metadata.
    validated = validate_join(rows, expected_pairs, methods)
    digest = hashlib.sha256(json.dumps(validated, sort_keys=True, ensure_ascii=False,
                                       separators=(",", ":"), allow_nan=False).encode("utf-8")).hexdigest()
    pair_manifest = tuple(Pair(r["prompt_id"], r["seed"], r["category"], r["group_id"])
                          for r in validated if r["method"] == baseline)
    prompt = per_prompt_means(validated, pair_manifest, methods)
    groups = defaultdict(lambda: defaultdict(dict))
    for r in prompt:
        groups[r["category"]][r["group_id"]].setdefault(r["prompt_id"], {})[r["method"]] = r["value"]
    categories = sorted(groups)
    group_lists = {c: [groups[c][g] for g in sorted(groups[c])] for c in categories}

    def aggregate(selected):
        category_values = []
        for c in categories:
            values = [v for group in selected[c] for v in group.values()]
            category_values.append({m: float(np.mean([v[m] for v in values])) for m in methods})
        return {m: float(np.mean([v[m] for v in category_values])) for m in methods}

    point = aggregate(group_lists)
    rng = np.random.default_rng(seed)
    samples = []
    for _ in range(n_resamples):
        selected = {c: [group_lists[c][i] for i in rng.integers(0, len(group_lists[c]), size=len(group_lists[c]))]
                    for c in categories}
        samples.append(aggregate(selected))
    quantiles = [(1 - confidence) / 2, 1 - (1 - confidence) / 2]

    def interval(values):
        return [float(x) for x in np.quantile(values, quantiles, method="linear")]

    comparisons = {}
    for method in methods:
        if method == baseline:
            continue
        difference = point[method] - point[baseline]
        diffs = [s[method] - s[baseline] for s in samples]
        result = {"difference": difference, "difference_ci": interval(diffs)}
        if teacher is not None and method != teacher:
            denominator = point[teacher] - point[baseline]
            denominators = [s[teacher] - s[baseline] for s in samples]
            invalid = sum(d <= recovery_threshold for d in denominators)
            eligible = denominator > recovery_threshold
            result["recovery"] = {
                "numerator": difference, "denominator": denominator,
                "threshold": recovery_threshold,
                "percent": 100 * difference / denominator if eligible else None,
                "ci": interval([100 * d / den for d, den in zip(diffs, denominators)])
                      if eligible and invalid == 0 else None,
                "invalid_resamples": invalid,
                "status": "below_threshold" if not eligible else "unstable_bootstrap" if invalid else "eligible_descriptive",
            }
        comparisons[method] = result
    return {"method_means": point, "comparisons": comparisons,
            "metadata": {"seed": seed, "n_resamples": n_resamples, "confidence": confidence,
                         "rng": "numpy.default_rng/PCG64", "numpy_version": np.__version__,
                         "interval": "percentile, linear interpolation; exploratory",
                         "resampling": "groups within category; all seeds retained; equal category weight",
                         "group_counts": {c: len(group_lists[c]) for c in categories},
                         "n_prompts": len({r['prompt_id'] for r in prompt}),
                         "n_pairs": len(pair_manifest), "methods": list(methods),
                         "validated_rows_sha256": digest,
                         "baseline": baseline, "teacher": teacher,
                         "recovery_threshold": recovery_threshold}}
