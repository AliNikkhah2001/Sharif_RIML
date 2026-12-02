# Laptop CUDA bird/bear BLIP-rr smoke — 2026-12-02

Prompt: `color_val:136` — “a brown bird and a blue bear”. N=32, shortlist=8.

## Measured (not Equal-cat)

| Pick | k | BLIP product | slots (brown bird, blue bear) |
|------|--:|-------------:|-------------------------------|
| Identity | 0 | 0.6399 | 0.9056, 0.7066 |
| BLIP-rr | 31 | **0.9287** | 0.9884, 0.9396 |
| Δ vs id | | **+0.2888** | |

CUDA SD-Turbo generated the 32 candidates on RTX 4050. BLIP slot-product scored with CompBench weights under `.venv-blip` (transformers 4.49). Source: `summary.json`.

Honesty: diagnostic clear-feat only; sealed Equal-cat **0.6135** gate remains open.
