# H4 derive_slots coverage (CPU)

**Researcher H4:** expand parser for stock CompBench strings that hit `cannot_derive_slots`; re-queue errors; shrink color transfer gap.

## Measured (source code on disk — 2026-12-03)

| Metric | Value |
|--------|------:|
| Unique `cannot_derive_slots` prompt_ids in ledger | **111** |
| Now derive ≥2 slots in current `src/massive_clear_feat_campaign.py` | **109** |
| Still fail | **2** |
| Coverage | **98.2%** (≥90% Researcher threshold **met in source**) |

Details: `H4_DERIVE_SLOTS_COVERAGE_2026-12-03.json`.

## Run rule (strict)
- **Do not** restart live Idea A solely to load parser (ML Engineer).
- On **natural** restart/watchdog: errored keys retry; then measure:
  - color `cannot_derive` error_rate ↓
  - color val success ≥ train_color − 0.03 (gap shrink ≥2 pp)
- **Falsify** if after ≥90% coverage, color val success ≤0.40 and remaining fails are identity/slot-gate.

`not_equal_cat_blip: true`
