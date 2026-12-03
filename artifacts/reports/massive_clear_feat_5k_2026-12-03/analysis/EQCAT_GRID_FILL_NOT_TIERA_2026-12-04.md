# EQCAT grid PNG fill (not Tier-A) 2026-12-04

Updated: `2026-12-03T21:47:58.673318+00:00`

Copied **best N32 candidate** (not Tier-A success) into bank `successes/val/` for Equal-cat prompt coverage:

| prompt_id | prior fail mode | fill file |
|-----------|-----------------|-----------|
| color_val:193 | Δ&lt;delta_min (identity high) | `*_eqcat_fill_kbest.png` |
| texture_val:15 | Δ=0 identity-tied | same |
| texture_val:207 | Δ&lt;delta_min | same |
| texture_val:30 | min-slot weak | same |

**Fence:** these are **not** Tier-A clear-feat successes. Sidecar JSON sets `tier_a_success:false`. Used only so stage-from-bank / post-5k decode has a PNG per Equal-cat prompt_id. Official Equal-cat still needs 12-seed decode + CUDA BLIP-VQA.
