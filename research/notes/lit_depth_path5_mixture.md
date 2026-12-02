# Path 5 literature depth: stochastic mixtures and noise mappers

**Checked:** 2026-11-22. Source-backed scan for the diversity-aware stochastic mixture in `reports/path-5.tex`. No experiment was run. Author numbers below are not reproduced.

**Question.** At one unranked draw, can a conditional mixture over correction modes keep prompt alignment while representing useful variation in a ReNO correction?

**Status of the hypothesis.** Multimodality of the teacher is not established. The stored teacher emits one selected target per prompt and initial noise. A mixture can be trained anyway, but a likelihood gain, or more diverse images, would not by itself show that the teacher has several modes.

## What would have to be true

1. **Multi-valued teacher.** For a fixed prompt and initial noise, more than one correction is a valid high-reward outcome, and their average is a poor target. Bishop's mixture density network paper is the classical statement of that risk, not evidence that ReNO has it.
2. **Identified components.** With one target per input, extra diagonal Gaussians have to be identified by something other than that single point. They are not.
3. **One-draw alignment.** A single sample from the mixture has to match a deterministic mapper on prompt-paired VQA at the same generator budget. Gallery diversity from many seeds is a different question.

## Verdict

No paper in this scan trains a K-component conditional mixture by imitating one stored ReNO latent per `(prompt, initial noise)`, then draws once. The nearest stochastic mappers predict **one** Gaussian correction and train it with a reward, not with a paired ReNO likelihood. ReNO's diversity result compares **different initial noises**. It does not repeat one start and report several selected endpoints. No paper combines mapper-side token routing, a frequency split of the correction, and a radial constraint.

## Nearest neighbors

| Source | What it actually does | Why it is not Path 5 | Stable link and local PDF |
|---|---|---|---|
| Kim, Kim, and Ye, **LeNO**, arXiv:2611.06255v1, 4 Nov 2026 | Learns an anchor-conditioned residual on a frozen few-step generator. Training draws several Gaussian actions around one predicted mean, `a = ημ_θ(z, c) + σε` with **fixed** scale `σ`, and compares their rewards with local GRPO. Inference applies one correction. Gaussian noise is projected to preserve the anchor norm, with a KL bound to the prior. The abstract says quality and diversity are largely preserved. | One Gaussian around one mean, not K predicted components. Reward, not imitation of a stored ReNO latent. Pages read do not show an SD-Turbo row. Norm projection is geometry only. | [abs](https://arxiv.org/abs/2611.06255v1). `leno-arxiv-2611.06255v1.pdf` |
| Tong, Zhu, Hu, Yang, and Zhao, **Noise Projection**, arXiv:2510.14526v1, 16 Oct 2025 | Text-conditioned projector on SDXL. Cross-attention, a mixture-of-experts router, and a UNet. The head predicts `μ` and `σ` and samples `ε_refined = μ̂ + σ̂ ⊙ ε_normal`, with a penalty toward `μ̂ ≈ 0`, `σ̂ ≈ 1`. Trained with VLM scores and a quasi-DPO objective. One forward pass replaces best-of-many sampling. Authors say outputs become more alike, and they use FID and Inception Score as evidence of a narrower distribution. | Single diagonal Gaussian, not a mixture over modes. Experts route features; they are not correction modes. SDXL, not SD-Turbo. The reported effect is **less** spread, which is a warning for a diversity rationale. | [abs](https://arxiv.org/abs/2510.14526v1). `noise-projection-arxiv-2510.14526v1.pdf` |
| Eyring et al., **Noise Hypernetworks**, NeurIPS 2025, arXiv:2508.09968 | Deterministic residual `x̂_0 = x_0 + f_φ(x_0)`, optionally prompt-conditioned through LoRA, trained to tilt rewards on frozen distilled generators including SD-Turbo. Stochasticity is the base Gaussian draw. | One function of one noise. Not a mixture, and not paired imitation of a ReNO trajectory. Already the project's direct amortization prior. | Local `noise-hypernetworks-arxiv-2508.09968.pdf` |
| Zhou et al., **Golden Noise / NPNet**, arXiv:2411.09502v5, 17 Jul 2025 | Supervised map from a source noise and prompt to one target noise. Targets come from DDIM inversion with mismatched classifier-free guidance scales. Loss is MSE. Architecture uses singular values plus a residual. Preference metrics (PickScore, HPSv2, aesthetic score, ImageReward, CLIPScore, MPS). Turbo experiments use DreamShaper-xl-v2-turbo, not `stabilityai/sd-turbo`. | One target per pair, same identification limit as regression. Deterministic. Diversity is discussed as a side effect of filtering and a small text-embedding coefficient, not as a measured within-input mixture. | [abs](https://arxiv.org/abs/2411.09502v5). `golden-noise-arxiv-2411.09502v5.pdf` |
| Chen et al., **FIND**, arXiv:2407.19453v1, 28 Jul 2024 | Policy optimization of the initial-noise distribution so reward-aligned noises are more likely. The generator stays a standard denoiser once the noise is drawn. | Changes which noise is likely. It does not emit a K-component distribution over a correction of a fixed noise, and it does not imitate ReNO pairs. | [abs](https://arxiv.org/abs/2407.19453v1). `find-arxiv-2407.19453v1.pdf` |
| Bishop, **Mixture Density Networks**, Aston NCRG/94/004, 1994 | Least squares approximates a conditional average. For a multi-valued inverse, that average need not be a valid answer. An MDN outputs mixture weights, means, and variances. | The reason to **test** a mixture if repeated teacher targets disagree. Not a diffusion result, and not evidence that this teacher disagrees with itself. | Already stored: `bishop-mixture-density-networks-1994.pdf` |
| Sohn, Lee, and Yan, conditional VAE, NeurIPS 2015; Ho, Jain, and Abbeel, DDPM, NeurIPS 2020 | Stochastic conditional families. These are the assignment's M2 and M3. | A mixture is another conditional family. Their existence does not show ReNO corrections are multimodal or that K>1 helps at one draw. | Already stored |

## Diversity, without a learned mixture

These papers change a **set** of initial noises. They do not amortize several modes of one `(prompt, z)`.

| Source | Procedure | Metrics the authors use | Budget relative to one draw |
|---|---|---|---|
| Kim, Um, and Ye, **CNO**, ICLR 2026, arXiv:2510.03813v3 | Contrastive loss in Tweedie space pushes a batch of initial noises apart and anchors each to its own reference. Tested on SD 1.5, SDXL, and SD3. | Precision, recall, density, coverage, CLIP, PickScore, ImageReward, mean pairwise similarity, Vendi | Optimization steps on a batch, then one denoise per noise |
| Harrington, Koepke, Karthik, Darrell, and Efros, **collapse recovery**, arXiv:2601.00090v2, 1 May 2026 | Test-time noise optimization against mode collapse on SDXL-Turbo and Flux.1 schnell. Compares feature objectives. Authors report that users preferred set-level objectives (DPP, Vendi) over pairwise ones in their study. | Pairwise DINO, DreamSim, LPIPS; also color histogram, L2, DPP, Vendi; quality by CLIPScore or HPSv2 | Many optimization steps per prompt |
| Shi, Jin, Liu, and Gu, **MoNO**, arXiv:2607.23937v1, 27 Jul 2026 | Sequential Riemannian updates on an affine low-frequency sphere: fixed noise norm and frozen high frequencies. Includes single-step SDXL-Turbo. | Pairwise LPIPS (VGG), pairwise DreamSim, Vendi on DINOv2; CLIPScore, CLIP-IQA, HPSv2 | Several manifold steps per new sample. Not SD-Turbo |
| Jia, Shen, and Wang, **Couple to Control**, arXiv:2605.11311v1, 11 May 2026 | Joint design of a gallery. Each noise stays marginally standard Gaussian; repulsion couples them. Amortized optimization of the coupling matrix recovered the analytic repulsive coupling on their diversity objectives. SD 1.5, SDXL, SD3. | Pixel L2, mean pairwise SSCD cosine (MSS), Vendi on SSCD; CLIP and PickScore. Background task also uses LPIPS | Sampling a gallery can match independent cost. The coupling is across K images, not modes of one image |
| Kasaei et al., **CARINOX**, TMLR Feb 2026, arXiv:2509.17458v4 | N independent reward optimizations from different Gaussian starts, then best-of-N. Main setting N=5. Includes SD-Turbo. On MS-COCO they report FID, density, and coverage against ReNO and describe the quality/diversity drop as small. | FID, density, coverage (Naeem et al.). Compositional scores are the main claim | N full trajectories. That is a larger inference budget than one mapper draw |
| Wang, Huang, Zhu, Russakovsky, and Wu, **The Silent Assistant** (NoiseQuery), arXiv:2412.05101v3, 1 Aug 2025 | Retrieves a noise from an offline library. v1 HTML used the title "The Silent Prompt"; the stored PDF is v3 and uses "The Silent Assistant". | DIV: standard deviation of DINOv2 embeddings over 20 images per prompt. Figure 6 legend prints NoiseQuery 1.0996 and random noise 1.1069. Authors call these comparable | Retrieval, not a trained correction distribution |
| Jena et al., **reward–diversity tradeoffs / AIG**, arXiv:2409.06493v1 | Fine-tuning, not noise mapping. Reward fitting can collapse modes. They plot recall, FID, and spectral distance against the base model. | Recall relative to the base generator, FID, spectral distance | Different intervention |

**How to read LPIPS here.** Zhang, Isola, Efros, Shechtman, and Wang, arXiv:1801.03924v2, define LPIPS as a **distance**: larger means more different. MoNO and Harrington use it that way. ReNO does not. ReNO §4.5 and appendix E.6 call LPIPS and DINO "similarity scores" and say higher values mean **less** diversity. Do not copy ReNO's arrow onto a Zhang LPIPS implementation.

**Set-level scores.** Friedman and Dieng, **Vendi Score**, arXiv:2210.02410v2, is the set entropy used by CNO, MoNO, Couple to Control, and Harrington. It needs a gallery. One draw has no Vendi score. FID and Inception Score compare populations with a reference or a split; they do not measure modes of one `(prompt, z)`.

## Is the ReNO teacher multimodal?

**No source in this scan establishes that.**

Eyring et al., ReNO, arXiv:2406.04312v2, Algorithm 1 (appendix E.1):

- Draw one `ε_0 ~ N(0, I)`.
- Run one Nesterov trajectory with gradient clipping.
- Return the image with the highest reward **along that trajectory**.

That is best-of-trajectory on one path. An intermediate iterate can beat the final iterate. That is not a set of modes, and the published algorithm returns the image, not a catalogue of endpoints.

§4.5 and Table 4 measure diversity across **50 different seeds** (different initial noises) for PartiPrompts. The table caption says 100 prompts; the section text and appendix E.6 say 110 prompts (10 from each of 11 challenges). Reported scores, which the authors treat as similarity (lower means more diverse in their reading):

| | LPIPS | DINO |
|---|---|---|
| SD-Turbo | 0.382 ± 0.043 | 0.770 ± 0.101 |
| SD-Turbo + ReNO | 0.246 ± 0.046 | 0.712 ± 0.132 |

Their hypothesis is that optimization moves noise away from the Gaussian mean and that this increases diversity **across seeds**. They do not restart the same `(prompt, ε_0)`.

CARINOX, arXiv:2509.17458v4, says reward landscapes are highly non-convex, so a poor initialization can stall, and therefore draws N different starts. Figure 6 is about different seeds. That supports multi-start search. It does not show two selected latents from one start.

Numerical nondeterminism of one configured run is untested in these papers and in this scan.

## Has anyone combined routing, frequency, and geometry?

**Not as one mapper, and not with a mixture.**

Partial stacks, and the piece each one lacks:

| Stack | Has | Lacks |
|---|---|---|
| LeNO | Residual correction of a given noise, one Gaussian action, norm projection, one inference correction | Token routing, Fourier split, K modes, ReNO-pair likelihood |
| Noise Projection | Cross-attention, MoE routing, one predicted `(μ, σ)`, soft standard-Gaussian anchor | Fourier residual split, radial ball, K modes. SDXL |
| InitNO, arXiv:2404.04650v1 | Cross-attention response and self-attention conflict, plus KL of `N(μ, σ²)` to `N(0, I)`. Test-time on SD 1.4 | A learned mapper, a frequency split, a mixture |
| MoNO | Low-frequency subspace intersected with a fixed-norm sphere. Diversity objective | Token routing, a learned map, SD-Turbo (they use SDXL-Turbo) |
| FreSca, arXiv:2504.02154v3 | Scales the classifier-free-guidance residual in frequency | A noise mapper. The assignment's SD-Turbo example uses guidance 0, so that residual is absent |
| FreeInit, arXiv:2312.07537v2 | Replaces high-frequency video-noise content and refines low frequencies | Image correction mapper, routing, radial penalty |
| Jiralerspong et al., arXiv:2502.10236v2 | Frequency-shaped **forward** noise during diffusion training | Inference correction, routing, geometry ball |
| Attend-and-Excite, A-STAR, Divide-and-Bind | Attention losses during denoising | A correction mixture and a Fourier/radial mapper head |

Falck et al., arXiv:2505.11278v1, analyze diffusion in Fourier space. MoNO cites that analysis. The paper is not a combined controller.

## Near misses that are different problems

- Balaji et al., **eDiff-I**, arXiv:2211.01324v5: an ensemble of expert **denoisers**, not a mixture over initial-noise corrections.
- Blessing, Jia, and Neumann, **Gaussian mixture priors**, ICLR 2025, arXiv:2503.00524v1: priors for sampling unnormalized densities. Not text-to-image noise correction.
- Wang and Zhou, **Mix-DDPM**, ACM TOMM 2024, [doi:10.1145/3672080](https://doi.org/10.1145/3672080): Gaussian-mixture noise in the forward process, summarized as a global offset. Abstract only; no open PDF stored. The ACM HTML listed two authors and may be incomplete. Not a conditional correction head.
- Zhang, Chang, Li, and Forsyth, arXiv:2401.02097v1: a principal-component mixture as a retail-image **initialization**. Abstract read; PDF not stored. Not a ReNO correction MDN.
- Miao et al., **Noise Diffusion**, arXiv:2411.16503v2, and Tang et al., **DNO**, arXiv:2405.18881v3: test-time noise optimization. No learned mixture.
- DOODL (Wallace et al., arXiv:2303.13703v2) and D-Flow (Ben-Hamu et al., arXiv:2402.14017v2): differentiate through sampling to optimize a source latent. ReNO cites this line. They are per-image optimization, not an amortized mixture.

## What would falsify the Path 5 rationale

1. **Same-input repeats.** Rerun the pinned teacher on identical `(prompt, z, config)`. If selected latents match up to numerical noise, extra mixture components are not identified by the data.
2. **Likelihood, only if repeats disagree.** If repeats actually differ, compare held-out target likelihood at K=1 against K=2 and K=4. No gain means the extra components are not earning their parameters.
3. **One-draw alignment.** Freeze K, the variance floor, and the first-draw policy. Compare prompt-paired VQA and latent error with identity, the teacher, and a trained M1 at the same draw count. A diversity story that needs best-of-K is a different budget; the checked-in sweep turns ranking off.
4. **Do not cite ReNO Table 4 as teacher multimodality.** Those rows are different seeds.

## Search limits

Targeted search of noise-optimization, amortization, mixture, and frequency/attention papers, plus PDFs already in `research/literature/papers/`. Not a complete citation graph of ReNO. The arXiv API query failed; version stamps were read from the stored PDFs. SHA-256 hashes are in `research/literature/papers/manifest.json` and `artifacts/pipeline_notebook_run/lit_depth_path5.json`.
