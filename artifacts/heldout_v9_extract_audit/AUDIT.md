# Held-out Equal-cat audit (no new BLIP scores)

Written: 2026-12-02T23:01:23.858664+00:00

## Equal-cat recomputed from category means

| Method | Recomputed | Published | Match |
|--------|-----------:|----------:|:-----:|
| random | 0.613509 | 0.6135 | yes |
| teacher | 0.742713 | 0.7427 | yes |
| m1 | 0.589001 | 0.5890 | yes |
| m2 | 0.588147 | 0.5881 | yes |

Recovery% (τ=0): M1 **-18.97%**, M2 **-19.63%**.

## Why M1/M2 can sit below random

- Sampled 40 groups from `heldout-images.zip`.
- Mean latent MSE vs `initial.npy`: M1 **0.000215757**, M2 **0.000169057** (near identity).
- Selection val MSE: M1 **0.04138825218976486**, M2 **0.04136478772076356** (≈0.041 identity floor).
- Texture is the main Equal-cat drag (random 0.523 vs M1 0.459 / M2 0.469).

## M3

- No M3 PNGs in the zip. Failures recorded: **720** (`Selected M3 checkpoint yields nonfinite/invalid images; skipped without aborting other methods.`).
- Selection validation MSE: **1587.7353583560848** (numerically broken vs M1/M2).

## Next

Fresh official BLIP-VQA over the frozen zip is required before replacing README/report numbers.
