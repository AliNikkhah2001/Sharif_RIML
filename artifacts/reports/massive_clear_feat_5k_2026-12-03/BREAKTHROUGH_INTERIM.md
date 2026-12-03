# Breakthrough interim — massive clear-feat (not Equal-cat)

Updated: 2026-12-03T09:07:54Z

## Tier A (BLIP-rr labeled) — live

- successes: **954 / 5000**
- majors: 619 (val majors 102)
- val attempts: 360 · train/val success rates ~0.45 / ~0.41
- **Val persistence:** `supported` (`eval/persistence_report.md`) — majors persist on held-out prompts at similar rates

## Tier B (Read-validated binding)

- audited PASS/SOFT-PASS count: **5** (growing; fail-closed when metric lies)
- Notable PASS: `color_val:136` N=32 bird+blue bear; `color_val:124` brown cup + blue elephant

## Sealed Equal-cat (>0.6135)

- **Not measured yet.** Kaggle accelerator quota API returns 403 on primary/secondary.
- Local CUDA continues clear-feat labeling; Equal-cat needs official CompBench Disentangled BLIP-VQA 180-pair follow-on when GPU quota available.

## Honesty

`not_equal_cat_blip: true` on all campaign rows. Persistence support is for BLIP-rr success labels, not Equal-cat.

## Ops (updated 2026-12-03T09:09:38Z)

- Generated PNG prune reclaimed ~1.5GB; successes retained.
- Equal-cat: encrypted secrets only contain primary/secondary Kaggle — meysam/cyrus keys not in bundle. Primary GPU quota historically 0 until **2026-12-05**; API quota endpoint 403. Plan: on 2026-12-05 run Lane-B / equal-cat follow-on per `research/notes/equal_cat_scarce_gpu_plan_2026-12-02.md` once quota returns; do not fake Equal-cat from BLIP-rr.
- Live Tier A: 959/5000 · Tier B PASS/SOFT: 6
