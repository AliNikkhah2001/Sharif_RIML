# Prompt cluster performance — massive clear-feat 5k

Generated: `2026-12-03T11:38:55.311455+00:00`

**Metric disclosure:** local BLIP slot-product / Idea A (SD-Turbo×N→CLIP shortlist→BLIP). `not_equal_cat_blip=true`. Do **not** claim Equal-cat; sealed random Equal-cat **0.6135** is baseline honesty only.

Ledger rows: **2874**. Status successes: **1130**.

## Yield table (train vs val × category)

| split | category | attempts | successes | majors | success_rate | major_rate | n_thin |
|-------|----------|---------:|----------:|-------:|-------------:|-----------:|:------:|
| train | color | 1064 | 466 | 314 | 0.4380 | 0.2951 | no |
| train | shape | 700 | 313 | 199 | 0.4471 | 0.2843 | no |
| train | texture | 717 | 351 | 201 | 0.4895 | 0.2803 | no |
| train | ALL | 2481 | 1130 | 714 | 0.4555 | 0.2878 | no |
| val | color | 300 | 118 | 81 | 0.3933 | 0.2700 | no |
| val | shape | 85 | 45 | 28 | 0.5294 | 0.3294 | no |
| val | texture | 8 | 3 | 2 | 0.3750 | 0.2500 | yes |
| val | ALL | 393 | 166 | 111 | 0.4224 | 0.2824 | no |

### Starvation / thin-n flags

- **texture_val_starvation**: attempts=8, successes=3 — val/texture n<<30; do not treat rates as stable transfer evidence

## Train → val transfer (by category)

| category | train succ | val succ | Δ succ (val−train) | train major | val major | Δ major | val n_thin |
|----------|-----------:|---------:|-------------------:|------------:|----------:|--------:|:----------:|
| color | 0.4380 | 0.3933 | -0.0446 | 0.2951 | 0.2700 | -0.0251 | no |
| shape | 0.4471 | 0.5294 | 0.0823 | 0.2843 | 0.3294 | 0.0451 | no |
| texture | 0.4895 | 0.3750 | -0.1145 | 0.2803 | 0.2500 | -0.0303 | yes |

## Held-out persistence (from `eval/persistence_report.json`)

- verdict: **supported** (supported=True)
- fail_closed: False
- train success/major: 0.4560 / 0.2878
- val success/major: 0.4205 / 0.2821
- note: Held-out persistence is for BLIP-rr / local slot-product labels only; not Equal-cat.

## Error type × stream snapshot

- error_type_counts: `{'none': 2731, 'runtime': 6, 'cannot_derive_slots': 137}`
- streams_observed: `{'0': 2584, '1': 283, '2': 7}`

## Delta buckets (all rows)

`{'ge_0.50': 378, '0.05_to_0.20': 645, '0_to_0.05': 1116, 'null': 143, '0.20_to_0.50': 592}`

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

