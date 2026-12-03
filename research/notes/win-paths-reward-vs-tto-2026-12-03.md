# Win paths after MSE falsification (2026-12-03)

Companion to LaTeX `\S\ref{sec:win-paths-research}` in `reports/results/win_paths_research_2026-12-03.tex`.

## Settled: what will not win as currently trained

| Approach | Why | Evidence |
|----------|-----|----------|
| M1 FiLM CNN MSE→z* | Mean + radial shrink ~1.5% of ‖z‖; not ReNO Δ | Equal-cat 0.5890; audit cos(M1,M2)=0.83 |
| M2 CVAE MSE/ELBO | Same; K=8 MSE oracle +0.23% | 0.5881 |
| M3 Δ-diffusion | Broke then off-manifold | Soft-fail / omitted |
| Offline NPNet-style MSE | Literature: marginal / blurry in noise space | LeNO; NoiseRefine |
| IR-only TTO as CompBench claim | IR↑ anti-binds | § ir-vs-binding |

## What can still win

### A — Reward-trained amortization
- **HyperNoise** (arXiv:2508.09968): LoRA residual on frozen SD-Turbo; loss ½‖f‖² − r(G(z+f)); ~70k prompts; author GenEval 0.49→0.57; train 6×H100; infer +0.1s. Repo: https://github.com/ExplainableML/HyperNoise (no SD-Turbo weights released).
- **LeNO** (arXiv:2611.06255): residual + NormProj + Local GRPO; scalar rewards; author RTX 4090; GoldenNoise offline = marginal. No public code found (2026-11-22 / 2026-12-03).
- **This lab:** scaled T4 replica (small LoRA, 1–2 rewards) → sealed Equal-cat with bootstrap. Do **not** call residual-MSE “HyperNoise.”

### B — Test-time (already moving binding here)
- Joint ReNO teacher: Equal-cat 0.7427 sealed.
- Noun-min BoN + BLIP-rr: gate-15 mean Δ +0.362 local; Read wins bird/tin/tire-bottle; fail-closed cricket.
- Cost: N× decode + BLIP; ReNO ~20s/img A100 (author).

### C — Sealed Equal-cat (mandatory)
Beat **0.6135** (prefer ≥0.6435) on 180 pairs + Read panels. Diagnostics ≠ seal.

## Execution order
1. Optional Scarlett steps 1/2/6 GPU hygiene.
2. Laptop clear-feat (LAPTOP_GPU_CONTINUE.md).
3. T4: joint ReNO gate **or** scaled HyperNoise reward FT (Lane-B ≥10h).
4. Equal-cat seal only from official pathway.

## Key repos
- https://github.com/ExplainableML/ReNO
- https://github.com/ExplainableML/HyperNoise
- https://github.com/Karine-Huang/T2I-CompBench
- https://github.com/xie-lab-ml/Golden-Noise-for-Diffusion-Models
- https://github.com/xiefan-guo/initno
