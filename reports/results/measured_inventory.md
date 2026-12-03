# Measured inventory for final report

Generated UTC: 2026-12-03 (manual refresh after repaired M3 Equal-cat)

Values below are from frozen artifacts only. Audited Equal-cat VQA from `EQUAL_CAT.json` (vqav9 + repaired M3 2026-12-03); Recovery% remains gated.

## Ready to cite now

| Item | Artifact | What it supplies | Not supplied |
|---|---|---|---|
| Mapper selection | `artifacts/kaggle_selection_bundle_v1/selection.json` | val latent MSE winners M1/M2 + original M3 | VQA/FID/latency |
| M3 repaired checkpoint | `artifacts/m3_retrain_fixed_20261203T122949Z` | schedule-fixed + $x_0$; val MSE 0.0806 | sealed Equal-cat win |
| Teacher train/val | `artifacts/teacher_merged_1260_v1` | 1260 pairs | test split |
| Mapper export | `artifacts/mapper_real_export_v1` | 1080/180 tensors | test images |
| Teacher test | `artifacts/teacher_test_180_v1` | 180 test pairs | image VQA |
| Held-out images (orig) | `artifacts/heldout_complete_v9` | 720 PNG (random/teacher/M1/M2); original M3 soft-fail | original M3 images |
| Held-out images (repaired M3) | `artifacts/heldout_m3_regen_20261203T133158Z` | 180 apply-path PNGs | latent MSE/cosine for M3 |
| Held-out Equal-cat VQA | `artifacts/heldout_equal_cat_complete_20261203/EQUAL_CAT.json` | category×method means incl. repaired M3 0.5403 | Recovery%/FID |
| Held-out VQA (M1/M2 source) | `artifacts/kaggle_vqa_v9_primary/vqa_summary.json` | category×method BLIP-VQA means (pre-M3-repair) | repaired M3 |
| Path 2 suite | `artifacts/kaggle_path2_suite_output/path-suite-2-suitev1/suite_report.json` | 21 trials, val-MSE selection | path-specific held-out VQA |
| Path 3 suite | `artifacts/kaggle_path3_suite_output/path-suite-3-suitev1/suite_report.json` | 3 trials, val-MSE selection | path-specific held-out VQA |
| Path 4 suite | `artifacts/kaggle_path4_suite_output/path-suite-4-suitev1/suite_report.json` | 3 trials, val-MSE selection | path-specific held-out VQA |
| Path 5 suite | `artifacts/kaggle_path5_suite_output/path-suite-5-suitev1/suite_report.json` | 5 trials, val-MSE selection | path-specific held-out VQA |

## Pending (do not invent)

- Recovery% (withheld: no positive teacher_gain_gate in vqa_summary.json)
- FID only if reference/protocol defensible

## Figures under `reports/figures/measured/`

- `mapper_selection_val_mse.png` — M1/M2 + original M3 (~1587) + repaired M3 (0.0806) val MSE (log scale)
- `heldout_vqa_by_category.png` — Equal-cat category×method bars incl. repaired M3
- `path2_suite_val_mse.png` — Path 2 trial curve
- `path3_suite_val_mse.png` — Path 3 trial curve
- `path4_suite_val_mse.png` — Path 4 trial curve
- `path5_suite_val_mse.png` — Path 5 trial curve
