# M2 CVAE + multi-sample probe — 2026-12-02

**Status:** Complete-but-not-promote. **Not** Equal-cat BLIP-VQA.  
**Bar unchanged:** random Equal-cat **0.6135** / teacher **0.7427**.

## Setup
- Export: `artifacts/mapper_export_expscale_partial_v1` (720 train / 151 val; no sealed test)
- Model: production M2 CVAE, prompt-conditioned, zero-init output
- Device: MPS, 15 epochs, batch 16
- Trials: `m2_w128_ld16_zinit`, `m2_w32_ld16_beta01`, `m2_w128_ld32_zinit`
- Artifacts: `artifacts/teacher_joint_m2_full_2026-12-02/`

## Prior-mean validation MSE vs identity (0.041105)

| Trial | Best val MSE | Best ep | Rel vs id |
|-------|-------------:|--------:|----------:|
| m2_w128_ld16_zinit | 0.041065 | 7 | +0.10% |
| **m2_w32_ld16_beta01** | **0.041012** | 5 | **+0.23%** |
| m2_w128_ld32_zinit | 0.041068 | 10 | +0.09% |

First trial ep15 briefly exploded (`val_mse≈43`) — best checkpoint retained at ep7.

## Multi-sample oracle (K=8) on best ckpt
Selector = latent MSE to teacher `z*` (capacity upper bound, **not** reward/BLIP).

| | MSE | Rel vs id |
|--|---:|---:|
| Identity | 0.041105 | — |
| Prior mean | 0.041012 | +0.23% |
| Mean-of-K | 0.041012 | +0.23% |
| Best-of-K oracle | 0.041008 | +0.23% |

Artifact: `artifacts/m2_multisample_val_probe_2026-12-02/summary.json`

## Inference
- CVAE prior-mean and oracle multi-sample stay ≈ identity on this joint partial export.
- Matches bottleneck-MLP lesson: seed-specific near-orthogonal residuals; amortized latent MSE / weak multi-sample without reward/BLIP selection does not buy CompBench binding.
- **Longer or wider M2 alone is not the path.**

## Next (ranked)
1. **Dec 5 Phase A** joint four-reward 50-pt ReNO noun gate (Kaggle autopush via launchd `com.riml.push-reno-gate`)
2. Full joint teacher → sealed Equal-cat BLIP-VQA (≥0.6435)
3. Only then true HyperNoise reward-tilt / multi-sample **with** reward or BLIP selection
