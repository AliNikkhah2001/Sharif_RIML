# Verified Equal-cat re-score (2026-12-03)

Local MPS Disentangled BLIP-VQA over frozen `heldout_complete_v9` images.

| Method | Recomputed Equal-cat | Published |
|--------|---------------------:|----------:|
| random | 0.613509 | 0.6135 |
| teacher | 0.742713 | 0.7427 |
| m1 | 0.589002 | 0.5890 |
| m2 | 0.588147 | 0.5881 |

Max |Δ| vs v9 primary category means: 1.67e-06.

**Verdict:** scoring reproduces the published numbers. Do not replace M1/M2 Equal-cat with different figures from this re-score. M3 remains unscored until a finite held-out image set exists from a fixed mapper.
