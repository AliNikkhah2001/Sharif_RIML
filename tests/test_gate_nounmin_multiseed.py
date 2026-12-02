"""CPU tests for Dec5 multi-seed noun-min gate helpers."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ENTRY = ROOT / "notebooks" / "kaggle_short_reno_gate" / "short_reno_gate_entry.py"


def _load():
    spec = importlib.util.spec_from_file_location("short_reno_gate_entry_test", ENTRY)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_prompt_index_and_noise_seeds_distinct():
    m = _load()
    idx = m.prompt_index_for_id("color_val:136")
    assert idx == 2
    seeds = m.noun_min_multiseed_noise_seeds("color_val:136", k=4)
    assert len(seeds) == 4
    assert len(set(seeds)) == 4
    assert seeds[0] == m.seed_for(idx) + 10_000


def test_pick_argmax_noun_min_uses_min_and_tie_keeps_earlier():
    m = _load()
    cands = [
        {"id": "a", "noun_sims": [0.20, 0.40]},  # min 0.20
        {"id": "b", "noun_min": 0.25},
        {"id": "c", "noun_sims": [0.25, 0.90]},  # min 0.25 — tie with b, keep b
    ]
    pick = m.pick_argmax_noun_min(cands)
    assert pick["id"] == "b"


def test_required_noun_plan_shape():
    m = _load()
    plan = m.required_noun_multiseed_plan(k=4)
    assert plan["n_trajectories"] == 12
    assert plan["gate_digest"] == m.GATE_DIGEST
    assert plan["not_equal_cat_blip"] is True
    ids = {t["prompt_id"] for t in plan["trajectories"]}
    assert ids == set(m.REQUIRED_NOUN_IDS)
