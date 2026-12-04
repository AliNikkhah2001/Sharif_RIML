# Clear-feat Equal-cat dedicated report

**PDF:** `reports/clear_feat_equal_cat_dedicated.pdf`  
**TeX:** `reports/clear_feat_equal_cat_dedicated.tex` → `results/clear_feat_equal_cat_dedicated_body_2026-12-04.tex`

## Headline (official CompBench BLIP-VQA)

| Category | Mean |
|----------|------|
| Color | 0.876 |
| Shape | 0.801 |
| Texture | 0.778 |
| **Equal-cat** | **0.818** |

Baselines (`artifacts/kaggle_vqa_v9_primary/vqa_summary.json`): random **0.6135**, teacher 0.7427, M1 0.5890, M2 0.5881.

## Fence

Clear-feat BoN ≠ joint ReNO teacher amortization. Noun-gate Read is mixed (bird PASS; tin/mouse/container FAIL). See `artifacts/reports/equal_cat_clearfeat_decode_180_2026-12-04/`.

## Build

```bash
cd reports && tectonic -X compile clear_feat_equal_cat_dedicated.tex
```
