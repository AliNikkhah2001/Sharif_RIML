# Large files kept out of GitHub

GitHub rejects blobs **≥ 100 MB**. This free-tier push therefore omits the paths below. They remain on the local disk and/or Kaggle.

| Path | Why omitted | Where to get it |
|------|-------------|-----------------|
| `data/raw/reno-staging/**` | Upstream SD-Turbo / HPS / ImageReward / CLIP / PickScore weights (~18 GB) | Hugging Face / ReNO inventory; local staging only |
| `data/external/blip/model_base_vqa_capfilt_large.pth` | Official BLIP-VQA weights (~1.4 GB) | CompBench / BLIP release |
| `artifacts/kaggle_teacher_downloads/**` | Duplicate kernel zip mirrors (~4.1 GB) | Same content as extracted `kaggle_teacher_expscale*_primary_dl/` and Kaggle kernels |
| `teacher-expscale-shard-0-of-2.zip` (repo root) | Duplicate zip | Extracted tree / Kaggle `reno-teacher-expscale-0-of-2` |
| `artifacts/kaggle_teacher_expscale1_primary_dl/teacher-expscale-shard-1-of-2.zip` | Zip &gt;100 MB | Extracted pairs beside it; Kaggle kernel |
| `artifacts/heldout_complete_v9/heldout-images.zip` | Zip &gt;100 MB | Unpacked held-out images / panels under `reports/figures/measured/heldout_panels/` |
| `artifacts/mapper_export_merged_v{1,2,3}/**/train.safetensors` | &gt;100 MB | Prefer `artifacts/mapper_export_expscale_partial_v1/` (tracked) or Kaggle dataset `alinikkhah2001/mapper-expscale-partial-v1` |
| `artifacts/mapper_real_export_v1/train.safetensors` | &gt;100 MB | Older 90-prompt export; partial/expscale exports preferred |

Everything else under `artifacts/` that is under 100 MB (checkpoints `.pt` when small enough, JSON, PNG, extracted teacher pairs, reports sync) is intended to be in this git remote.

Secrets (`~/.kaggle`, tokens, `.env`) are never committed.
