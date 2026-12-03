# Equal-cat clear-feat decode REPORT

Updated: `2026-12-03T21:47:58.601811+00:00`

**Fence:** `not_equal_cat_blip`. Do **not** claim sealed Equal-cat > 0.6135 until official CUDA BLIP-VQA mean is in.

- BoN settings: N=32, shortlist=8, idea=A, streams=12 (seed_index).
- Protocol deviation: clear-feat BoN ≠ joint ReNO 50-pt teacher.

## Stage-from-bank (partial)
- staged_rows=180 / grid=180
- missing prompt_ids≈0

## Next (CUDA)
```bash
.venv-tto/bin/python src/equal_cat_blip_vqa_followon.py --print-score-command
# Replace <OUT> with each absolute adapter_color_* / adapter_shape_* / adapter_texture_* dir.
```

