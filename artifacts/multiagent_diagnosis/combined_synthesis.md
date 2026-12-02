# Combined multi-agent synthesis (Researcher + Evaluator + local diagnostics)

## Bottom line
The supervised ReNO→mapper MSE path is **not** a viable route to the promote gate. More data/compute under the same objective will not get val MSE from ~0.0415 to ≪0.03. Distinguishable gains require **test-time reward optimization** and/or **reward-tilted amortization** (true HyperNoise), with **VQA** as the primary success metric.

## Why the current idea fails (theory + measurement + simulation)

1. **Identity floor.** Teacher targets satisfy \(\mathbb{E}\|y-z\|^2\approx 0.0416\). Only ~5% of samples are already below 0.03 identity MSE (Evaluator A).
2. **Tiny learnable gap.** Best HyperNoise/MLP gaps are ~1.5–2.2×10⁻⁴ (&lt;0.5% relative). Needed gap for MSE=0.03 is ~1.16×10⁻² (~50× larger).
3. **Scale-law backoff.** Inv-\(n\) fits asymptote at gap ≈ 2–3×10⁻⁴; 10× data still ~2×10⁻⁴; power-law cannot reach the gate (Evaluator B; local backoff).
4. **Oracle/capacity.** Val→val memorization still ~0.041; sibling-seed mean Δ **hurts** (0.052) — Δ is seed-specific, not a prompt-level map (Evaluator C). Historical single-prompt 12-seed memorize can hit ~0.011, but that does not transfer.
5. **Utility mismatch.** Held-out VQA: random 0.6135, teacher 0.7427, M1/M2 ~0.59 (below random) despite tiny MSE edges; correction cosine ~0.05 (Researcher).
6. **Naming trap.** `src/hypernoise_residual.py` is supervised MSE to stored \(z^*\), **not** HyperNoise paper loss \(\tfrac12\|f\|^2-r(g(z+f))\) (arXiv:2508.09968).
7. **TTO proxy contrast (Evaluator F).** Optimizing \(z\) toward teacher \(y\) hits MSE **0.0072** in 5 steps (below 0.03); feedforward never leaves the ~0.041 floor. Proxy ≠ real reward/VQA, but shows the *mechanism* that can clear the numeric gate.

## What we expect from the next paths
| Rank | Path | Distinguishing metric we expect |
|---|---|---|
| 1 | GPU short ReNO TTO (5/10/20) | VQA ≥ random+0.03; reward↑ vs identity |
| 2 | True HyperNoise reward-tilt LoRA | VQA toward teacher at 1 forward |
| 3 | LoRA MSE vs LoRA reward ablation | Isolates objective vs architecture |
| 4 | LeNO / Local GRPO | Backup scalar-reward amortization |
| 5 | Gate recalibration | VQA primary; MSE diagnostic only |

## Deprecated
Scaling FiLM/ConvResidualHyperNoise MSE pair counts to chase MSE≪0.03.

## Evidence index
See `combined_path_selection.json`, `evaluator_report.md`, `researcher_brief.md`, and figures under `figures/`.
