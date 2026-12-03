# Measured inventory for final report

Generated UTC: 2026-12-03 (manual refresh: single published M3)

Values below are from frozen artifacts only. Audited Equal-cat VQA from `EQUAL_CAT.json` (vqav9 + M3); Recovery% remains gated.

## Ready to cite now

| Item | Artifact | What it supplies | Not supplied |
|---|---|---|---|
| Mapper selection | `artifacts/kaggle_selection_bundle_v1/selection.json` | val latent MSE winners M1/M2 | VQA/FID/latency |
| M3 checkpoint | `artifacts/m3_retrain_fixed_20261203T122949Z` | floored $\bar\alpha$ + $x_0$; val MSE 0.0806 | sealed Equal-cat win |
| Teacher train/val | `artifacts/teacher_merged_1260_v1` | 1260 pairs | test split |
| Mapper export | `artifacts/mapper_real_export_v1` | 1080/180 tensors | test images |
| Teacher test | `artifacts/teacher_test_180_v1` | 180 test pairs | image VQA |
| Held-out images | `artifacts/heldout_complete_v9` + `heldout_m3_regen_20261203T133158Z` | 900 PNG (180×random/teacher/M1/M2/M3) | Qualitative panels include M3 |
| Held-out images (M3) | `artifacts/heldout_m3_regen_20261203T133158Z` | 180 apply-path PNGs | latent MSE/cosine for M3 |
| Held-out Equal-cat VQA | `artifacts/heldout_equal_cat_complete_20261203/EQUAL_CAT.json` | category×method means incl. M3 0.5403 | Recovery%/FID |
| Held-out VQA (M1/M2 source) | `artifacts/kaggle_vqa_v9_primary/vqa_summary.json` | category×method BLIP-VQA means | Recovery% |

## Pending (do not invent)

- Recovery% (withheld: no positive teacher_gain_gate)
- FID only if reference/protocol defensible

## Figures under `reports/figures/measured/`

- `mapper_selection_val_mse.png` — M1/M2 + M3 (0.0806) validation latent MSE (log scale)
- `heldout_vqa_by_category.png` — Equal-cat category×method bars incl. M3
