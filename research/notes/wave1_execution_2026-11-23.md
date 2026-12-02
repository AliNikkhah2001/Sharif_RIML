# Wave 1 execution log (2026-11-23)

## Auth
- Primary OAuth refresh OK; secondary KGAT OK
- Mount layout: `/kaggle/input/datasets/<owner>/<slug>/` (not `/kaggle/input/<slug>/`)

## Mapper sweep progress
| Trial | Account | Status | val MSE | notes |
|------|---------|--------|---------|-------|
| 0 M1 w16 | secondary | COMPLETE | 0.041393 | trial0r3 |
| 1 M1 w32 | primary | COMPLETE | (see metrics) | trial1r2 |
| 2 M1 w32 lr3e-4 | secondary | RUNNING | | t2 |
| 3 M2 w16 | primary | pushed | | t3 |

Artifacts under `artifacts/mapper_real_trials/`.
Selector: `src/select_mapper_checkpoints.py`.
Path notebooks built: `artifacts/kaggle_path{2,3,4,5}_real_export_v1`.
