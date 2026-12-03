# Equal-cat staging

Updated: `2026-12-03T21:11:13.505397+00:00`

## Ready locally
- `src/equal_cat_blip_vqa_followon.py --dry-run` → `dry_run_ok: true`, 180 seed grid planned, BLIP checkpoint path OK.
- Does **not** generate 180 images or score Equal-cat until noun-gate + GPU authorize.

## Blockers
- Kaggle `primary` / `secondary` accelerator quota API: **403 Forbidden**.
- tertiary/quaternary `kaggle.json` missing under `~/.kaggle/accounts/`.
- Clear-feat Tier A / Tier B ≠ sealed Equal-cat mean over Color/Shape/Texture.

## Next when GPU auth works
1. Phase A short ReNO gate → noun Read (bird/tin/volcano).
2. `notebooks/kaggle_equal_cat_180` 180 images.
3. Official Disentangled BLIP-VQA → claim only if mean > **0.6135**.
