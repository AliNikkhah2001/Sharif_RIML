# Prompt cluster performance — massive clear-feat 5k

Generated: `2026-12-03T12:01:04.511240+00:00`

**Metric disclosure:** local BLIP slot-product / Idea A (SD-Turbo×N→CLIP shortlist→BLIP). `not_equal_cat_blip=true`. Do **not** claim Equal-cat; sealed random Equal-cat **0.6135** is baseline honesty only.

Ledger rows: **3003**. Status successes: **1174**.

## Yield table (train vs val × category)

| split | category | attempts | successes | majors | success_rate | major_rate | n_thin |
|-------|----------|---------:|----------:|-------:|-------------:|-----------:|:------:|
| train | color | 1150 | 510 | 338 | 0.4435 | 0.2939 | no |
| train | shape | 700 | 313 | 199 | 0.4471 | 0.2843 | no |
| train | texture | 718 | 351 | 201 | 0.4889 | 0.2799 | no |
| train | ALL | 2568 | 1174 | 738 | 0.4572 | 0.2874 | no |
| val | color | 300 | 118 | 81 | 0.3933 | 0.2700 | no |
| val | shape | 85 | 45 | 28 | 0.5294 | 0.3294 | no |
| val | texture | 50 | 24 | 17 | 0.4800 | 0.3400 | no |
| val | ALL | 435 | 187 | 126 | 0.4299 | 0.2897 | no |

### Starvation / thin-n flags

- none

## Train → val transfer (by category)

| category | train succ | val succ | Δ succ (val−train) | train major | val major | Δ major | val n_thin |
|----------|-----------:|---------:|-------------------:|------------:|----------:|--------:|:----------:|
| color | 0.4435 | 0.3933 | -0.0501 | 0.2939 | 0.2700 | -0.0239 | no |
| shape | 0.4471 | 0.5294 | 0.0823 | 0.2843 | 0.3294 | 0.0451 | no |
| texture | 0.4889 | 0.4800 | -0.0089 | 0.2799 | 0.3400 | 0.0601 | no |

## Held-out persistence (from `eval/persistence_report.json`)

- verdict: **supported** (supported=True)
- fail_closed: False
- train success/major: 0.4570 / 0.2871
- val success/major: 0.4299 / 0.2897
- note: Held-out persistence is for BLIP-rr / local slot-product labels only; not Equal-cat.

## Error type × stream snapshot

- error_type_counts: `{'none': 2853, 'runtime': 6, 'cannot_derive_slots': 144}`
- streams_observed: `{'0': 2653, '1': 343, '2': 7}`

## Delta buckets (all rows)

`{'ge_0.50': 399, '0.05_to_0.20': 678, '0_to_0.05': 1158, 'null': 150, '0.20_to_0.50': 618}`

## Cluster axes

Full machine-readable cluster table (category×split×outcome, delta buckets, error type, stream, fail_class) is in `PROMPT_CLUSTER_PERFORMANCE.json` → `clusters`.

- n_clusters: 71

## Ranked ML interventions (actionable, from measured fail classes)

1. **Raise N / diversify streams on hard nouns** — dominant fail class is `best_equals_identity` (BoN never beats k0). Amplify N=32 already flipped `color_val:136` bird to Read PASS; streams still skew stream0≫stream1≫2 (6 configured, 3 observed).
2. **Rebalance sampling toward `texture_val`** — attempts=5 (n_thin); transfer gap is not estimable. Keep official CompBench prompts; change stream/schedule weights only.
3. **Expand `derive_slots` / ATTRIBUTE_SLOTS for sentence prompts** — 137 `cannot_derive_slots` (spatial/copular sentences); watchdog already retries these keys after parser fixes.
4. **Per-slot gate / min-slot objective** — 318 `slot_gate_fail_despite_delta` + 109 `slot_gate_fail`: product Δ can rise while one slot stays <0.55; prefer min-slot or reject single-slot wins.
5. **Identity-ceiling policy** — 338 fails with identity already ≥ slot_min and weak Δ; either accept identity-as-success when slots pass, or require harder negatives / larger N instead of burning attempts.
6. **Read Tier-B filter before Equal-cat** — high-Δ majors include FAIL-CLOSED (bird miss, shape glyph, texture gallery mismatch). Do not promote Tier-A labels alone.

## Regenerating

```bash
python src/analyze_massive_clear_feat_clusters.py \
  --out artifacts/reports/massive_clear_feat_5k_2026-12-03
```

