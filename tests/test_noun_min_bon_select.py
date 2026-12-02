"""CPU unit tests for noun-min BoN gate prompt table (no SD-Turbo)."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from noun_min_bon_select import GATE_NOUN_PROMPTS  # noqa: E402


def test_gate_noun_prompts_match_required_ids():
    ids = {row["prompt_id"] for row in GATE_NOUN_PROMPTS}
    assert ids == {"color_val:136", "shape_val:83", "shape_val:181"}
    for row in GATE_NOUN_PROMPTS:
        assert len(row["nouns"]) == 2
        assert row["required"]
        assert all(isinstance(n, str) and n for n in row["nouns"])


def test_attribute_slots_align_with_entry_when_importable():
    sys.path.insert(0, str(ROOT / "notebooks" / "kaggle_short_reno_gate"))
    from short_reno_gate_entry import ATTRIBUTE_SLOTS, REQUIRED_NOUN_IDS  # noqa: WPS433

    assert set(REQUIRED_NOUN_IDS) == {row["prompt_id"] for row in GATE_NOUN_PROMPTS}
    for row in GATE_NOUN_PROMPTS:
        assert tuple(row["nouns"]) == ATTRIBUTE_SLOTS[row["prompt_id"]]
