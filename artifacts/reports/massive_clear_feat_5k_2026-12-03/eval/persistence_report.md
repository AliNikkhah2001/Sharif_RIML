# Massive clear-feat — val persistence eval

Updated: 2026-12-03T17:04:32.629158+00:00
Schema: `massive-clear-feat-persistence-eval-v1`

## Metric honesty

- **not_equal_cat_blip: true** — BLIP slot-product rerank only.
- **Does not** measure or claim Equal-cat BLIP-VQA or comparison to random **0.6135**.

## Ledger counts

| split | attempts | successes | majors (Δ≥0.2) | success rate | major rate |
|-------|----------|-----------|-----------------------------------|--------------|------------|
| train | 4375 | 1945 | 1212 | 0.4446 | 0.2770 |
| val | 445 | 190 | 127 | 0.4270 | 0.2854 |

## Persistence verdict

- **verdict:** `supported`
- **claim permitted (val_attempts≥30):** True
- **supported:** True

### Gates

- **G1_min_val_attempts:** pass=True
- **G2_not_equal_cat_disclosure:** pass=True
- **G3_min_val_majors:** pass=True
- **G4_val_success_rate_floor:** pass=True
- **G5_val_major_rate_vs_train:** pass=True
- **G6_val_major_bootstrap_ci_lb_gt_0:** pass=True

## Artifacts

- artifact_ok: True
- missing files: 0

Regenerate: `python src/massive_clear_feat_eval_persist.py`
