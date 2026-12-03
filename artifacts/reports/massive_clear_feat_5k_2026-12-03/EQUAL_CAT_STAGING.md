# Equal-cat staging (local prep; no Equal-cat score yet)

Updated: 2026-12-03T10:01Z

## Verdict

- **dry_run_ok: true** (`artifacts/equal_cat_blip_vqa_followon/dry_run.json`)
- **clears_random_0_6135: false** — VQA not run; no Equal-cat mean claimed
- Sealed Equal-cat still gated on Kaggle GPU quota (refresh target **2026-12-05**)

## Dry-run evidence

| Check | Status |
| --- | --- |
| BLIP VQA checkpoint path + zip markers | `load_path_ok` (1,446,244,375 B); `torch_load` not called |
| spaCy `en_core_web_sm` | loaded (3.8.0); binding noun chunks OK for color_val:136 / shape_val:83 / shape_val:181 |
| Official `configs/vqa.yaml` | restored to Google pretrained URL (`url_count==1`); local weight substituted only in disposable WORK copy at score time |
| Seed grid | 180 rows (`seed_grid.json`); phase-A seed overlaps = 0 |
| Images scored | 0 |

## Blockers to live Equal-cat

1. Primary/secondary Kaggle accelerator quota historically 0 until 2026-12-05; quota API often 403.
2. meysam/cyrus API keys not in encrypted secrets bundle — use `kaggle_as.sh` only if keys are present on host.
3. Do not substitute laptop BLIP-rr campaign deltas for Equal-cat.

## Launch when quota returns

1. Confirm GPU hours > 0 on an authorized account.
2. Prefer Lane-B ≥10h only after gate binds; for Equal-cat follow-on use `src/equal_cat_blip_vqa_followon.py` (not `--dry-run`) on CUDA with the 180-pair seed grid.
3. Score with official Disentangled BLIP-VQA Color/Shape/Texture; Equal-cat = mean of three category means; clear only if mean > **0.6135**.

## Honesty

Campaign Tier A/B under `massive_clear_feat_5k_2026-12-03` is **not** Equal-cat. Staging only proves the follow-on can start when GPU is available.

## Quota recheck (2026-12-03T12:15:30.808710+00:00)
- primary `kaggle quota`: **403 Forbidden**
- tertiary/quaternary: `kaggle.json` missing on host
- Still no sealed Equal-cat score; do not launch follow-on yet.

## Key inventory (2026-12-03T12:18:20.072362+00:00)
- Host has `~/.kaggle/accounts/{primary,secondary}` only (secondary: access_token, no kaggle.json).
- `tertiary`/`quaternary` paths from `artifacts/kaggle_accounts/registry.json` are **missing** on this Linux host (`~/.kaggle/accounts/tertiary|quaternary/kaggle.json`).
- Quota API 403 on primary+secondary — sealed Equal-cat still blocked; restore meysam/cyrus keys or wait GPU refresh ~2026-12-05.

