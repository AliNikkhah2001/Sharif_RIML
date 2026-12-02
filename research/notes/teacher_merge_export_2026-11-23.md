# Teacher merge + export (2026-11-23)

## Inputs
- Shard 0: `artifacts/kaggle_fresh12_outputs/shard0/extracted/teacher-fresh11-shard-0-of-2/dataset` — present 633, missing 0, complete
- Shard 1: Desktop download copied to `artifacts/kaggle_fresh15_shard1/teacher-fresh14-shard-1-of-2/dataset` — present 627, missing 0, complete
- Manifests and provenance byte-identical; split_design `approved-automated-bounded`

## Outputs
- Merged: `artifacts/teacher_merged_1260_v1` — schema `reno-merged-shards-v1`, 1260 records
- Export: `artifacts/mapper_real_export_v1`
  - train: 1080 pairs, embedding dim 1024
  - validation: 180 pairs
  - prompts: 90 train / 15 validation
  - schema `mapper-real-export-v1`

## Config
- Updated `text_dim`/`token_dim` 768→1024 for real mapper/path configs to match export embeddings.

## Next
- Real M1/M2/M3 sweep on `artifacts/mapper_real_export_v1`
- Official CompBench BLIP-VQA + Main Results
