# Synthesis: multiagent researcher diagnosis (2026-11-30)

Primary deliverables:

- `artifacts/multiagent_diagnosis/researcher_brief.md`
- `artifacts/multiagent_diagnosis/researcher_findings.json`

## Bottom line

Supervised amortization of ReNO latents with MLP/FiLM/ConvResidualHyperNoise remains near identity (best val MSE ≈ 0.04128–0.04142 vs identity ≈ 0.0415). Promote gate unmet. Measured collapse is primarily **cross-prompt transfer failure** of \(\Delta\), compounded by **MSE-vs-reward objective mismatch**. More pairs of the same kind alone are **unlikely** to clear MSE ≪ 0.03.

## Pointers

Literature depth already in `research/notes/lit_depth_hypernoise_amortization.md`. This note only records the 2026-11-30 multiagent diagnosis handoff.
