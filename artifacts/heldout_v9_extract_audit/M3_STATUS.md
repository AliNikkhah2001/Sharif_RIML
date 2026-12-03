# M3 redo status (2026-12-03) — COMPLETE

## Original failure
- Selected checkpoint val MSE **1587.7**; 720 held-out soft-fails (nonfinite/invalid images).
- Cause: cosine `alpha_bar[-1] ≈ 2.4e-7` → DDIM `/sqrt(a)` explosion.

## Fixes applied (`src/production_mappers.py`)
- `alpha_bar.clamp(min=1e-3)`
- `x0.clamp(-20, 20)` during DDIM
- MPS-safe timestep RNG (CPU generator)
- CLIP `pooler_output` (not token mean)
- Optional `x0_weight` joint loss; strength argument on sample

## Retrain evidence (promoted)
- `artifacts/m3_retrain_fixed_20261203T122949Z/`: best val MSE **0.0806**, passed 5× identity gate, `x0_weight=1`.
- Earlier schedule-only cont: `...092250Z_cont/` val MSE **0.1556** (superseded for Equal-cat).

## Image regen (promoted)
- `artifacts/heldout_m3_regen_20261203T133158Z/`: 180 PNGs via `RewardStableDiffusion.apply` + Euler trailing, 0 fails.
- AutoPipeline decode of near-init maps collapses to garbage — do not use for M3 scoring.

## Equal-cat (published)
| Method | Color | Shape | Texture | Equal-cat |
|--------|------:|------:|--------:|----------:|
| random | 0.6975 | 0.6198 | 0.5232 | **0.6135** |
| teacher | 0.7561 | 0.7088 | 0.7633 | **0.7427** |
| M1 | 0.6947 | 0.6131 | 0.4593 | **0.5890** |
| M2 | 0.6929 | 0.6025 | 0.4691 | **0.5881** |
| M3 repaired | 0.6430 | 0.5082 | 0.4698 | **0.5403** |

Sources: M1/M2/`vqav9` re-score `artifacts/heldout_vqa_recompute_20261203T002201Z/`; M3 `artifacts/heldout_m3_vqa_20261203T133511Z/`; combined `artifacts/heldout_equal_cat_complete_20261203/`.

M3 is below random — not a sealed-gate win. Strength calib still picks identity for L2-to-\(z^\star\); Equal-cat uses protocol strength=1 on the repaired checkpoint.
