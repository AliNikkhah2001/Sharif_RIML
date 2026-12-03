# Breakthrough interim — massive clear-feat (not Equal-cat)

Updated: 2026-12-03T10:01Z

## Tier A (BLIP-rr labeled) — live

- successes: **~1045 / 5000** (~45% attempt yield)
- majors: ~666 (val majors ~110)
- val attempts: ~388 · train/val success rates ~0.45 / ~0.41
- **Val persistence:** `supported` — majors persist on held-out prompts at similar rates

## Tier B (Read-validated binding)

- audited PASS/SOFT-PASS count: **6** (of 11 audited; fail-closed when metric lies)
- Notable PASS: `color_val:136` N=32 bird+blue bear; `color_val:124` brown cup + blue elephant; `color_val:50` green apple + blue backpack

## Sealed Equal-cat (>0.6135)

- **Not measured yet.** Local **staging complete**: `dry_run_ok: true` — see `EQUAL_CAT_STAGING.md`.
- Kaggle GPU remaining historically 0 until **2026-12-05**; do not fake Equal-cat from BLIP-rr.

## Honesty

`not_equal_cat_blip: true` on all campaign rows. Persistence support is for BLIP-rr success labels, not Equal-cat.

## Ops

- Campaign + watchdog alive under flock; Idea A N=8/shortlist=4; BLIP CPU one-shot.
- spaCy installed via binary wheels on Python 3.14; `vqa.yaml` restored to pristine pretrained URL for dry-run.
- Generated PNG prune previously reclaimed ~1.5GB; successes retained.
