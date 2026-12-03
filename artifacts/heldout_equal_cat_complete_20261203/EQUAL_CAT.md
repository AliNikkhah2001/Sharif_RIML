# Verified Equal-cat (2026-12-03)

| Method | Color | Shape | Texture | Equal-cat |
|--------|------:|------:|--------:|----------:|
| random | 0.6975 | 0.6198 | 0.5232 | 0.6135 |
| teacher | 0.7561 | 0.7088 | 0.7633 | 0.7427 |
| m1 | 0.6947 | 0.6131 | 0.4593 | 0.5890 |
| m2 | 0.6929 | 0.6025 | 0.4691 | 0.5881 |
| m3 | 0.6430 | 0.5082 | 0.4698 | 0.5403 |

## Notes
- M1/M2/random/teacher: re-score of frozen heldout_complete_v9 PNGs (MPS BLIP); match published within 2e-6.
- M3: checkpoint `artifacts/m3_retrain_fixed_20261203T122949Z/` (val MSE 0.0806); 180 images via RewardStableDiffusion.apply; MPS BLIP.
- M3 is below random; do not treat as beating 0.6135.
