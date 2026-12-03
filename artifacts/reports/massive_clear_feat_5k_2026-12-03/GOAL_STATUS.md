# GOAL STATUS

Updated: `2026-12-03T22:14:51.353020+00:00`

- **Equal-cat > 0.6135:** NOT MET. Stage-from-bank 180/180 is **seed-reuse diagnostic only** (`reused_bank_success_not_seed_matched`). Full 12-seed decode waits for quota≥5000 (`run_equal_cat_clearfeat_decode_after_5k.sh`).
- **Official scorer dry-run:** OK (`dry_run_ok=true`, spaCy + BLIP checkpoint path). CUDA BLIP_vqa command ready via `--print-score-command`.
- **Train-quota Idea A:** **2196 / 5000** (streams=8, ~107/h, ETA ~26h).
- **Tier B:** n=171 PASS+SOFT=109; val {'n': 78, 'verdicts': {'PASS': 26, 'SOFT-PASS': 24, 'FAIL-CLOSED': 28}, 'pass_soft': 50}.
- **External GPU:** Kaggle API 403; Vast search OK but **create/rent blocked (2FA required)**.
- `not_equal_cat_blip`.
