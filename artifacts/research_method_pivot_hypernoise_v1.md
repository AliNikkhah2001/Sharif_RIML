# Method pivot note: HyperNoise / reward-tilt amortization

## Why
Measured feedforward `(z, text) -> delta` collapses across prompts
(identity ~0.0415; improved MLP / HyperNoise gains <0.5%). Single-prompt memorize works.

## Measured probes (2026-11-30)
| Run | Data | Best val MSE | Identity | Promote (<0.03)? |
|---|---|---:|---:|---|
| ConvResidualHyperNoise | mapper_real_export_v1 (1080/180) | 0.041376 | 0.041521 | no |
| ConvResidualHyperNoise | expscalev2 shard2 (292/70) | 0.042159 | 0.042329 | no |
| ConvResidualHyperNoise | merged v1 (1352/270) | ~0.04130 (in progress) | 0.041478 | no |
| MLP m1 | expscalev2 shard2 | 0.042319 | 0.042329 | no |

## Infrastructure blockers
- Secondary GPU quota 0h until 2026-12-05
- Primary Kaggle OAuth expired (`kaggle auth login` required)
- expscale-1 COMPLETE (~434 pairs in logs) but kernels output HTML-403

## Next trainable path
Short-TTO / true HyperNoise reward-tilt (not supervised MSE to teacher latents).
Local smoke: `src/short_tto_runner.py` + `artifacts/short_tto_smoke_v1.json`.

## Gate
Promote only if held-out VQA beats random (0.6135) toward teacher (0.7427)
and/or latent MSE << 0.03.
