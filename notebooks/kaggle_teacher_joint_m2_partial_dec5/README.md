# Teacher-joint M2 partial (Dec 5)

**Not submitted** by this repo. Build with:

```bash
python src/build_teacher_joint_m2_kaggle.py --destination notebooks/kaggle_teacher_joint_m2_partial_dec5
```

## Prerequisites

1. Private Kaggle dataset with `train.safetensors` and `validation.safetensors` from `artifacts/mapper_export_expscale_partial_v1` (720/151 rows).
2. GPU quota after **2026-12-05** refresh (not used for Equal-cat BLIP until gate run completes).

## Kernel

- Slug: `alinikkhah2001/teacher-joint-m2-partial-dec5-v1`
- Default: 60 epochs, batch 16, CUDA, no internet.

## Outcomes

- Val latent MSE only — **not** promotion.
- Official Equal-cat BLIP-VQA remains the success gate (> **0.6135**).