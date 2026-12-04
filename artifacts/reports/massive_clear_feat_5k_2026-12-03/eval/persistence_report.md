# Massive clear-feat — val persistence eval

Updated: 2026-12-04T04:18:52.732314+00:00
Schema: `massive-clear-feat-persistence-eval-v1`

## Metric honesty

- **not_equal_cat_blip: true** — BLIP slot-product rerank only.
- **Does not** measure or claim Equal-cat BLIP-VQA or comparison to random **0.6135**.

## Ledger counts

| split | attempts | successes | majors (Δ≥0.2) | success rate | major rate |
|-------|----------|-----------|-----------------------------------|--------------|------------|
| train | 5828 | 2726 | 1728 | 0.4677 | 0.2965 |
| val | 456 | 195 | 130 | 0.4276 | 0.2851 |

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
