# Equal-cat clear-feat decode REPORT

Updated: `2026-12-03T23:59:57.306807+00:00`

**Fence:** `not_equal_cat_blip`. Do **not** claim sealed Equal-cat > 0.6135 until official CUDA BLIP-VQA mean is in.

- BoN settings: N=32, shortlist=8, idea=A, streams=12 (seed_index).
- Protocol deviation: clear-feat BoN ≠ joint ReNO 50-pt teacher.

## Adapter staging
- missing seed rows=0
- manifests=['color', 'shape', 'texture']

## Next (CUDA)
```bash
.venv-tto/bin/python src/equal_cat_blip_vqa_followon.py --print-score-command
# Replace <OUT> with each absolute adapter_color_* / adapter_shape_* / adapter_texture_* dir.
```

