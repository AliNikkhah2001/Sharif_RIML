# Measured inventory for final report

Generated UTC: 2026-11-29T05:56:50.489170+00:00

Values below are from frozen artifacts only. Audited category VQA means are filled from vqav9; Recovery% remains gated.

## Ready to cite now

| Item | Artifact | What it supplies | Not supplied |
|---|---|---|---|
| Mapper selection | `artifacts/kaggle_selection_bundle_v1/selection.json` | val latent MSE winners M1/M2/M3 | VQA/FID/latency |
| Teacher train/val | `artifacts/teacher_merged_1260_v1` | 1260 pairs | test split |
| Mapper export | `artifacts/mapper_real_export_v1` | 1080/180 tensors | test images |
| Teacher test | `artifacts/teacher_test_180_v1` | 180 test pairs | image VQA |
| Held-out images | `artifacts/heldout_complete_v9` | 720 PNG (M3 soft-fail) | M3 images |
| Held-out VQA | `artifacts/kaggle_vqa_v9_primary/vqa_summary.json` | category×method BLIP-VQA means | Recovery%/FID |
| Path 2 suite | `artifacts/kaggle_path2_suite_output/path-suite-2-suitev1/suite_report.json` | 21 trials, val-MSE selection | path-specific held-out VQA |
| Path 3 suite | `artifacts/kaggle_path3_suite_output/path-suite-3-suitev1/suite_report.json` | 3 trials, val-MSE selection | path-specific held-out VQA |
| Path 4 suite | `artifacts/kaggle_path4_suite_output/path-suite-4-suitev1/suite_report.json` | 3 trials, val-MSE selection | path-specific held-out VQA |
| Path 5 suite | `artifacts/kaggle_path5_suite_output/path-suite-5-suitev1/suite_report.json` | 5 trials, val-MSE selection | path-specific held-out VQA |

## Pending (do not invent)

- Recovery% (withheld: no positive teacher_gain_gate in vqa_summary.json)
- FID only if reference/protocol defensible

## Figures under `reports/figures/measured/`

- `mapper_selection_val_mse.png` — frozen M1/M2/M3 val MSE (log scale; M3 numerically broken)
- `path2_suite_val_mse.png` — Path 2 trial curve
- `path2_suite/` — 1 suite-native plots
- `path3_suite_val_mse.png` — Path 3 trial curve
- `path3_suite/` — 1 suite-native plots
- `path4_suite_val_mse.png` — Path 4 trial curve
- `path4_suite/` — 4 suite-native plots
- `path5_suite_val_mse.png` — Path 5 trial curve
- `path5_suite/` — 1 suite-native plots
