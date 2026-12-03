# Slot / sentence diagnostics 2026-12-04

Sentence attempts=1164 succ_rate=0.280 (template ~0.49).

Fail pattern buckets: {'the_X_the_Y': 201, 'other_long': 138, 'with': 153, 'comma': 16, 'with_its': 330}

Mean Δ fail=0.0383 succ=0.3361

by_slots_source_success: {"('ATTRIBUTE_SLOTS', True)": 1, "('ATTRIBUTE_SLOTS', False)": 1, '(None, False)': 344, "('derived', False)": 493, "('derived', True)": 325}

H4 expand already cleared derive_slots burn. Residual gap looks **generation hardness** more than missing slots (slots_source derived dominates). Kill criterion for parser-as-cause: after H4, sentence succ still 0.280 < 0.35 → **treat as generation hardness**, not more parser churn.
