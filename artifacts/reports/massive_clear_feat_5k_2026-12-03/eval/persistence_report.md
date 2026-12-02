# Massive clear-feat — val persistence eval

Updated: 2026-12-02T22:28:53.621964+00:00
Schema: `massive-clear-feat-persistence-eval-v1`

## Metric honesty

- **not_equal_cat_blip: true** — BLIP slot-product rerank only.
- **Does not** measure or claim Equal-cat BLIP-VQA or comparison to random **0.6135**.

## Ledger counts

| split | attempts | successes | majors (Δ≥0.2) | success rate | major rate |
|-------|----------|-----------|-----------------------------------|--------------|------------|
| train | 2 | 2 | 2 | 1.0000 | 1.0000 |
| val | 0 | 0 | 0 | — | — |

## Persistence verdict

- **verdict:** `insufficient_val_data`
- **claim permitted (val_attempts≥30):** False
- **supported:** False

### Gates

- **G1_min_val_attempts:** pass=False
- **G2_not_equal_cat_disclosure:** pass=True
- **G3_min_val_majors:** pass=False
- **G4_val_success_rate_floor:** pass=False
- **G5_val_major_rate_vs_train:** pass=False
- **G6_val_major_bootstrap_ci_lb_gt_0:** pass=False

**FAIL CLOSED: --claim-persistence requires val_attempts>=30 (observed 0).**

## Artifacts

- artifact_ok: True
- missing files: 0

Regenerate: `python src/massive_clear_feat_eval_persist.py`
