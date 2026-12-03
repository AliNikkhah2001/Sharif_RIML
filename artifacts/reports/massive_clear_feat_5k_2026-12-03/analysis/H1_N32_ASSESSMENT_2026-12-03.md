# H1 / A1 N=32 assessment

Generated: `2026-12-03T19:58:46.006032+00:00` · `not_equal_cat_blip`

## Result — **SUPPORTED** (do not claim Equal-cat)

| arm | Read PASS+SOFT | notes |
|---|---:|---|
| N=8 baseline (15 ids) | **1**/15 | H1_N8_BASELINE |
| N=32 sl=8 (same 15) | **9**/15 | this wave |

Falsify (`P+S(N32)≤P+S(N8)` AND major lift&lt;0.10): **not met**.

### Where N=32 helped
- `color_val:136` bird PASS; `color_train:148` red bird+cow PASS; `color_train:295` blue elephant+backpack PASS; `color_val:19` red cake+blue suitcase PASS; size pairs `shape_train:242` PASS / `:196` SOFT.

### Where it still fails (optimize next)
- Fine geometry `shape_val:8`, `shape_train:156` FAIL-CLOSED → **H5/B1**
- Hard bird `color_val:135`, `color_train:102` still FAIL
- `color_val:174` mouse binding FAIL

Tier A on full 20-id panel: success 19/20, majors 18/20 — metric≠Read.
