# Parallel self-contained Kaggle suites (2026-11-27 18:21 UTC)

## Design
One notebook per path suite: train **all** configured trials → latent eval → checkpoints → plots → `suite_report.json` (no cross-kernel aggregation).

Builders: `src/build_path_suite_kaggle.py`, `src/path_suite_runner.py`.
Held-out+VQA mega notebook: `src/build_eval_pipeline_kaggle.py` (internet for SD-Turbo staging on provider disk).

## Launched GPU kernels
| Kernel | Account | Role |
|--------|---------|------|
| [research-path2-suite-suitev1](https://www.kaggle.com/code/alinikkhahiyan/research-path2-suite-suitev1) | secondary | Path2 all 21 trials + plots |
| [research-path4-suite-suitev1](https://www.kaggle.com/code/alinikkhahiyan/research-path4-suite-suitev1) | secondary | Path4 baseline+radial×2 + plots |
| [research-path3-suite-suitev1](https://www.kaggle.com/code/alinikkhah2001/research-path3-suite-suitev1) | primary | Path3 trials 1–3 + plots |
| [research-path5-suite-suitev1](https://www.kaggle.com/code/alinikkhah2001/research-path5-suite-suitev1) | primary | Path5 all 5 trials + plots |

## Datasets
- `alinikkhah2001/mapper-selection-v1` uploaded (frozen M1/M2/M3 ckpts)
- `alinikkhahiyan/mapper-selection-v1` (secondary mirror)
- `teacher-merged-1260-v1` upload in progress for heldout-eval-pipeline-v1

## Still blocked until teacher upload + SD stage
- `heldout-eval-pipeline-v1`: held-out images + BLIP-VQA + plots in one kernel

## Fix v2 (re-pushed)
Root cause: suite pre-created trial output dirs; `research_kaggle_runtime` requires empty output (`mkdir exist_ok=False`).
Re-pushed kernel version 2 for all four suites after fix.
