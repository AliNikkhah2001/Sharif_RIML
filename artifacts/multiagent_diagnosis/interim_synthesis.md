# Interim synthesis (local diagnostics; awaiting Researcher/Evaluator)

## Claim under test
Supervised amortization `(z, e) → y` of ReNO teacher latents can drive val MSE ≪ 0.03 (or a clear VQA win) by scaling data/compute.

## Measured evidence against the claim
| Run | n_train | best MSE | identity | gap |
|---|---:|---:|---:|---:|
| hypernoise_local_v1 | 1080 | 0.041376 | 0.041521 | 1.5e-4 |
| hypernoise_merged_v1 | 1352 | 0.041279 | 0.041478 | 2.0e-4 |
| hypernoise_merged_v2_dedup | 1714 | 0.041421 | 0.041623 | 2.0e-4 |

- Absolute gap stays ~1e-4 while identity floor is ~0.0415.
- Promote gate 0.03 requires gap ≈ 0.0116 — **~50–80× larger** than anything observed.

## Local backoff / simulation (`local_backoff_metrics.json`)
- Ridge probe of pooled residual from `e` (and `e+z`) yields **negative R²**; mean cosine(pred Δz, true Δz) ≈ **0.05**.
- Scale-law fit on historical gaps has **positive** slope `b≈0.70` (gap does not shrink with n) → `gate_reachable_under_powerlaw: false`.

## Same- vs cross-prompt ceiling (`same_vs_cross_strong.json`)
- Same-prompt held-seed gap ≈ 1.0e-4; cross-prompt ≈ 1.6e-4; Δz cosine ≈ 0.05–0.06.
- Single-prompt leave-one (4 seeds) best gap ≈ **1.1e-3** — still nowhere near 0.03.
- Interpretation: failure is **not primarily cross-prompt transfer**; the MSE target itself is nearly identity-optimal / weakly structured.

## Why the supervised path is the wrong objective
1. **Identity is already a strong MSE minimizer** for these teacher pairs; learnable structured residual is tiny.
2. **More data cannot manufacture signal** that PCA/probe analyses do not show as transferable.
3. Short-TTO smoke (`src/short_tto_runner.py`) shows that **optimizing at test time against a clear objective** recovers large relative gains on synthetic residuals — suggesting the missing piece is a **test-time / reward objective**, not a better offline MSE fit.

## Distinguishable-gain criteria (working)
- MSE: drop ≥ **0.005** vs identity (stretch) or reach **≤ 0.03** (promote).
- VQA: absolute lift ≥ **0.03** on held-out categories, or win vs identity/random with CI.

## Candidate paths expected to move metrics (pre-agent; to be ranked with Researcher/Evaluator)
1. **Real GPU short-TTO / reward ascent** on ImageReward/HPS/PickScore (or ReNO’s own multi-reward) starting from z — measure VQA/reward, not latent MSE.
2. **Amortize the optimizer (HyperNoise-style)** predicting update direction/step from reward gradients, not Δz MSE to a frozen teacher.
3. **Trajectory / multi-step distillation** from teacher optimization traces (not final latent only).
4. **Prompt-conditioned adapters with reward feedback** (offline RL / DPO-style on ranked images) if TTO shows reward headroom.
5. **Abandon latent-MSE promote gate** as primary; keep it as diagnostic only.

## Files
- `artifacts/multiagent_diagnosis/local_backoff_metrics.json`
- `artifacts/multiagent_diagnosis/same_vs_cross_strong.json`
- `artifacts/multiagent_diagnosis/figures/*`
