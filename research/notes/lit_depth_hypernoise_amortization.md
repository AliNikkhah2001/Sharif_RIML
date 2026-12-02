# Literature depth: Noise Hypernetworks and amortized noise optimization

Checked 2026-11-22. This note reads primary PDFs and repository listings. It reports no new experiment. Author numbers below are quotations of those papers, not measurements on this project's hardware, teacher, or prompt subset.

The assignment in `research/PROJECT_BRIEF.md` remains the study. Amortizing reward-guided initial-noise optimization is prior art. The proposed distinction is a controlled comparison of three supervised mapper families on the same explicit ReNO pairs \((p, z, z^\*)\), with \(f(z, e(p)) \rightarrow \hat\Delta \approx z^\* - z\). That comparison was not found in the sources below. Absence from this search is not a novelty certificate.

## Citation correction

| Record | Identity |
|---|---|
| Noise Hypernetworks | Luca Eyring, Shyamgopal Karthik, Alexey Dosovitskiy, Nataniel Ruiz, Zeynep Akata. *Noise Hypernetworks: Amortizing Test-Time Compute in Diffusion Models*. arXiv:2508.09968v1, 13 Aug 2025. Local PDF `research/literature/papers/noise-hypernetworks-arxiv-2508.09968.pdf`, SHA-256 `b14d6875a1511455848f912d438e8e79577194432e3d783e4914929fb8c69497` (recomputed 2026-11-22; matches the 2026-11-19 manifest). A NeurIPS 2025 proceedings PDF is posted at `https://proceedings.neurips.cc/paper_files/paper/2025/file/89436358ed603dd2665b5c1e20c36658-Paper-Conference.pdf`. That file was not byte-compared with arXiv v1. |
| Code | `https://github.com/ExplainableML/HyperNoise`, MIT, default branch `main`, API `pushed_at` 2025-12-05. Training entry `main.py` builds a PEFT LoRA config. |
| Do not cite | arXiv:2407.16807 is Mikhail Terekhov and Caglar Gulcehre, *In Search for Architectures and Loss Functions in Multi-Objective Reinforcement Learning* (submitted 2024-07-23). It is a multi-objective RL paper. It is not HyperNoise. |

## What HyperNoise actually trains

Source: local arXiv v1 PDF, sections 3 and 4 and appendix B.

The generator \(g_\theta\) stays frozen. A noise network predicts a residual and the steered noise is \(x_0 + f_\phi(x_0, c)\). The practical loss, their Equation 11 and Algorithm 1, is

\[
\mathcal{L}_{\mathrm{noise}}(\phi) = \mathbb{E}\big[\tfrac12 \|f_\phi(x_0)\|^2 - r(g_\theta(x_0 + f_\phi(x_0)))\big].
\]

The \(\ell_2\) term is their tractable stand-in for \(\mathrm{KL}(p_0^\phi \| p_0)\) under a small residual and a Gaussian prior. The reward term tilts that noise distribution. Algorithm 1 states that training does not use target samples from \(p^\star\), \(p^{\mathrm{base}}\), or \(p_{\mathrm{data}}\). It uses Gaussian noise, the frozen generator, a differentiable reward, and, when conditional, prompt samples.

Implementation facts from the same PDF:

- \(f_\phi\) is LoRA on the frozen generator, including its text pathways. Appendix B says they first tried a parameterization that did not reuse those pathways and found text conditioning difficult with limited data. Rank 128 and alpha 256 are the SD-Turbo setting in their hyperparameter table; an appendix remark says rank 64 was nearly as strong on their ablation.
- The last-layer LoRA is initialized so \(f_\phi = 0\) at step 0.
- Preference training uses the ReNO reward mix: ImageReward, HPSv2.1, PickScore, and CLIP, with the paper's ReNO weights. Prompts: about 70k from Pick-a-Pic v2, the T2I-CompBench train set, and ABC-6K. SD-Turbo images are \(512^2\). That SD-Turbo run uses SGD, learning rate \(10^{-3}\), batch 48, about 25 epochs. The appendix says those preference runs used 6 H100 GPUs.
- Inference is one forward of \(f_\phi\), then the frozen generator. There is no second mapper pass and no learned halting rule.

Author-reported GenEval means, Table 1, four seeds, their hardware. Columns are parameters (B), time (s), then mean. Read from the local PDF text, which lays the table out in column order:

| Method on SD-Turbo | Params (B) | Time (s) | GenEval mean |
|---|---:|---:|---:|
| SD-Turbo | 0.8 | 0.2 | 0.49 |
| + HyperNoise | 1.1 | 0.3 | 0.57 |
| + prompt optimization | 0.8 | 95.0 | 0.59 |
| + best-of-N | 0.8 | 10.0 | 0.60 |
| + ReNO | 0.8 | 20.0 | 0.63 |

The prose says SD-Turbo HyperNoise "nearly recovers most" of the ReNO gain and reaches 0.57. Sub-scores in the same column block: two-object 0.51 → 0.65 (ReNO 0.84), counting 0.38 → 0.50 (ReNO 0.60), position 0.07 → 0.14 (ReNO 0.11), attribution 0.14 → 0.22 (ReNO 0.36). These are not this project's numbers.

Appendix Table 5 reports SANA-Sprint color / shape / texture of 0.72 / 0.49 / 0.63 at one step and 0.75 / 0.53 / 0.64 with HyperNoise. The caption calls the benchmark T2I-CompBench and describes BLIP-VQA, but reference [66] is Park, Azadi, Liu, Darrell, and Rohrbach, *Benchmark for Compositional Text-to-Image Synthesis*, NeurIPS Datasets and Benchmarks 2021. That citation and the BLIP-VQA description do not name the same paper. The table is also SANA-Sprint, not SD-Turbo. Do not import it as an official Disentangled BLIP-VQA result for this study.

## Why HyperNoise is the baseline for M1–M3

Use it as the amortization control because it is the same authors' learned replacement for ReNO, on a frozen distilled generator, with the same reward family, and with an SD-Turbo column. The residual form \(z + f(z, c)\) is the same algebra as M1. The training problem is different.

| | HyperNoise | This study's M1–M3 |
|---|---|---|
| Target | Reward-tilted noise distribution \(p_0(z)\exp(r(g(z)))\) | One stored ReNO output \(z^\*\) per pair, the best-scoring point of a fixed teacher trajectory |
| Loss | \(\tfrac12\|\Delta\|^2 - r(g(z+\Delta))\), reward must be differentiable | M1: MSE of \(\hat\Delta\) to \(z^\*-z\). M2: conditional ELBO on that residual. M3: conditional diffusion loss on that residual |
| Pairs | None. Noise is resampled online | Explicit dataset \(\{(p, z, z^\*)\}\) built by the teacher before mapper training |
| Architecture | LoRA on the UNet, text pathways reused | Small prompt-conditioned networks. M1 residual CNN, M2 CVAE, M3 diffusion sampler over \(\Delta\) |
| Data scale in the paper | ~70k prompts, 6 H100s | Assignment design: 90 train prompts |
| Reported score | GenEval on their split and hardware | Required score is category-wise Disentangled BLIP-VQA on a sealed prompt subset |

A published 0.57 cannot be placed in the same row as a future BLIP-VQA number. HyperNoise's prompt pool includes the T2I-CompBench train set. A released HyperNoise checkpoint is therefore not a held-out control for prompts drawn from that train set, even if this project's own split is prompt-disjoint.

Their appendix also changes how a negative M1 result should be read. They report that a noise network which does not reuse the generator's text pathways conditioned poorly when data were limited. M1 is a small CNN on 90 prompts. If it loses to UNet-LoRA HyperNoise, the gap can be architecture and text interface rather than paired MSE versus reward tilting. The clean objective contrast is the same backbone trained either with their reward loss or with MSE to stored \(z^\*\). That contrast is not in their paper, and it is not required to finish M1–M3.

ReNO's saved \(z^\*\) is a selected trajectory point. HyperNoise's target is a tilted distribution. Matching \(z^\*\) in MSE does not imply sampling from that tilted distribution, and a high reward under their loss does not imply a small distance to a particular ReNO latent.

## Who tried similar ideas

Nearest first. "Similar" means a learned map that changes the initial noise of a frozen generator.

| Work | What they actually did | Relation to M1 / M2 / M3 |
|---|---|---|
| HyperNoise, arXiv:2508.09968v1 | Online residual LoRA, reward minus an \(\ell_2\) penalty, no stored \(z^\*\) | Same residual algebra as M1 and the same ReNO reward family. Different loss, no pairs, no CVAE, no diffusion over \(\Delta\) |
| LeNO, Hongeun Kim, Jeongsol Kim, Jong Chul Ye, arXiv:2611.06255v1, 4 Nov 2026 | Anchor-conditioned residual mean, Gaussian action, norm projection, Local GRPO on scalar rewards. LoRA on the generator. SDXL-Turbo and SANA-Sprint in the reported image settings | Closest later amortization paper. The introduction explicitly separates Golden Noise (offline favorable pairs) from HyperNoise (differentiable reward gradients) and presents scalar-reward residual transport as the remaining case. No stored teacher latent, no CVAE, no diffusion chain on \(\Delta\). No code or checkpoint link was found in the PDF or by repository search on 2026-11-22. Their HyperNoise comparison is retrained on SDXL-Turbo or SANA-Sprint, not `stabilityai/sd-turbo` |
| Golden Noise / NPNet, Zhou, Shao, Bai, Zhang, Xu, Han, Xie, arXiv:2411.09502v5 | 100k pairs of source noise and target noise plus prompt. Target comes from DDIM inversion with a CFG-scale gap, then a preference filter. NPNet predicts singular values and a text-conditioned residual. Loss is MSE in noise space | Closest open supervised pair trainer. The teacher is inversion-plus-filter, not ReNO gradient steps. The code's model menu is `unet`, `vit`, `svd_unet`, and combinations, not a CVAE and not a diffusion model of \(\Delta\). Pipelines named in the README: SDXL, SD 2.1, DS-turbo, DiT. The paper's turbo model is DreamShaper-xl-v2-turbo |
| NoiseRefine, Ahn et al., arXiv:2412.03895v1 (*A Noise is Worth Diffusion Guidance*) | Builds inversion pairs, then trains a LoRA residual so unguided denoising matches a guided image in pixel \(\ell_2\). Gradients inside the denoiser are stopped (their multistep score distillation). They write that fitting the inversion noise directly in noise space is limited by inversion error | Pair construction followed by image-space distillation. Replaces classifier-free guidance. It is not reward tilting and not MSE to a ReNO latent. HyperNoise's related work cites this paper as supervision from selected noise pairs; the training loss in the PDF is image distance |
| Noise Projection, Tong, Zhu, Hu, Yang, Zhao, arXiv:2510.14526v1 | A separate projector reads noise and a text embedding and emits \(\mu, \sigma\). Refined noise is \(\mu + \sigma \odot \epsilon_{\mathrm{init}}\), with a KL that pulls \((\mu, \sigma)\) toward \((0, 1)\). A reconstruction term matches the VAE decode to the projector's intermediate feature. The training signal is quasi-DPO from a VLM reward model | Variational noise head, so the nearest architectural cousin of M2. The VAE does not see a teacher residual \(z^\*-z\), and the posterior is not \(q(\Delta \mid z, z^\*, p)\). No repository was named in the PDF |
| NoiseAR, Li, Liu, Zhang, Tan, Shum, arXiv:2506.01337v1 | Autoregressive Gaussian model of \(p(z_T \mid c)\). NLL on 100k \((c, z_T)\) pairs from one-step weak-to-strong inversion of Pick-a-Pic prompts, plus a 0.2-weighted reconstruction term. Optional later DPO | Learns a prompt-conditional noise prior. It samples a new \(z_T\) from \(c\). It does not take an anchor \(z\) and regress \(z^\*-z\). The released repo root has `try.py` and `eval.py`. The README todo still lists training code as unreleased (listing checked 2026-11-22) |
| ZeNO, Jeongsol Kim, Hongeun Kim, Jian Wang, Jong Chul Ye, arXiv:2605.11347v3 | Gradient-free per-sample noise search from reward values, framed as path-integral control | The test-time procedure LeNO amortizes. It is not a trained mapper. Local file is v3 (SHA below). The unversioned arXiv PDF URL returned the same bytes |

Papers that share vocabulary and are a different task:

- InitNO, NoiseDiffusion, and ReNO optimize noise at test time. They do not train \(f\).
- Direct LoRA fine-tuning of \(g_\theta\), which HyperNoise uses as its negative control, updates generator weights. Their redness experiment is the illustration that this can leave the image manifold while the noise residual stays closer to it.
- Diffusion2GAN and earlier ODE-pair distillation regress a student generator from noise to the teacher's image or latent. The student replaces \(g\), rather than correcting the noise that enters a frozen \(g\).
- Dior-CVAE puts a diffusion prior on a dialogue CVAE latent. It is not an image-noise corrector.

Search limit: arXiv, the papers' own related-work sections, and GitHub listings on 2026-11-22, using the queries named in `artifacts/pipeline_notebook_run/lit_depth_hypernoise.json`. This was not a full Semantic Scholar sweep. A paper outside that neighborhood could still train a CVAE or a diffusion model on ReNO residuals.

## Repositories that train on teacher noise pairs

| Repo | Checked 2026-11-22 | Trains on stored noise pairs? |
|---|---|---|
| `xie-lab-ml/Golden-Noise-for-Diffusion-Models`, Apache-2.0 | README documents `training/dataset_collection.py` (writes source/target `.npz`) and `training/main.py` (MSE training). Some training assets are linked from Google Drive rather than stored in git | Yes. Teacher is re-denoise sampling plus a preference filter, not ReNO |
| `ExplainableML/HyperNoise`, MIT | `main.py` samples noise and backpropagates the reward loss through frozen \(g\) | No stored \((z, z^\*)\) |
| `cvlab-kaist/NoiseRefine` | API license field empty. Default branch `gh-pages`. Root listing is `README.md`, `index.html`, `img/`, `qual/`, `static/`. Description: code and weights will be available soon | No trainable pair script in the listing. The paper's loss is image \(\ell_2\), not noise MSE |
| `HKUST-SAIL/NoiseAR` | Root has inference (`try.py`, `eval.py`) and experiment utilities. README todo: release training code and data | Pairs exist in the paper (100k). The trainer was not in the listing |
| LeNO, Noise Projection | No official repository located | No |

No notebook or repository in this search trains a CVAE, or a diffusion model, on corrections \(\Delta = z^\* - z\) from a ReNO teacher.

## Path 3 neighbors

Path 3 (`src/path3_refinement.py`, `reports/path-3.tex`) unrolls four shared residual steps \(z_{k+1} = z_k + g_\theta(z_k, z, e(p), k)\) with intermediate supervision to a fixed teacher latent, and a detached head that predicts log error. The stop rule sees only that prediction. Graves, *Adaptive Computation Time for Recurrent Neural Networks*, arXiv:1603.08983, is already the report citation. It studies halting in RNNs. It does not study noise mappers.

| Neighbor | What is halted or repeated | What it does not show |
|---|---|---|
| PonderNet, Banino, Balaguer, Blundell, arXiv:2107.05407v2 | A probabilistic halting loss for a pondering step | No diffusion latent and no teacher-noise residual |
| AdaDiff, Tang et al., arXiv:2309.17074v3. Code: `Tangshengku/AdaDiff`, MIT | A timestep-aware uncertainty head on intermediate UNet or transformer layers. The supervision is a function of the denoiser's prediction error. Exit when uncertainty is low. ECCV 2024 per the repository README | The halted computation is depth inside a denoiser step. The label is denoising error, not distance of a noise mapper to a stored \(z^\*\) |
| Moon, Choi, Yun, Yoon, Lee, Cho, Lee, arXiv:2408.05927v1. Code: `taehong-moon/ee-diffusion` | Early exit by a time-dependent block-dropping schedule. ICML per the README | The schedule depends on diffusion time, not on a per-example predicted residual risk |
| Ye et al., *Training-Free Adaptive Diffusion with Bounded Difference Approximation Strategy*, arXiv:2410.09873v1. Code: `UniModal4Reasoning/AdaptiveDiffusion`, Apache-2.0 | Skip denoiser steps when a third-order latent difference says the previous noise prediction can be reused. NeurIPS 2024 per the repository description | No learned head and no mapper. The criterion needs the sampler's own latent trajectory |

HyperNoise, LeNO, Golden Noise, and NoiseRefine each apply one noise-network evaluation. None of those papers allocate a variable number of residual-mapper passes with a detached error head. That specific Path 3 design was not found. The same search limit applies.

## Hypotheses this literature makes testable

These are proposals. They are not results.

1. **Objective.** On one frozen SD-Turbo and one prompt pool, reward-tilted LoRA (HyperNoise's loss) and MSE to stored ReNO \(z^\*\) (M1's loss) move GenEval, or BLIP-VQA, and latent MSE in different directions. Failure of the "pairs matter" claim: the reward-tilted model matches or beats the pair model on the sealed alignment metric at equal measured latency, including when latent MSE is worse.
2. **Architecture confound.** A small CNN trained with M1's loss underperforms UNet-LoRA trained with the same pair loss, in the direction HyperNoise's appendix suggests for text conditioning under limited data. Failure of that reading: the small CNN matches LoRA on held-out latent MSE and alignment.
3. **Family.** M2 or M3 beats M1 on alignment only if repeated teacher runs on a fixed \((p, z)\) produce more than one \(z^\*\). Failure: the teacher is effectively single-valued and M1 matches M2 and M3 on sealed VQA.
4. **Path 3.** At a matched mean step count, the risk head beats fixed 1/2/4 passes and a random policy with the same step histogram, on sealed VQA. Failure: the random policy matches it, or predicted latent error does not rank VQA gains. Checkpointing on four-step validation MSE can favor the full unroll; that selection rule has to be reported separately from the adaptive policy.

## Downloads

New PDFs are under `research/literature/papers/`. SHA-256 is of the local bytes. Titles were checked with `pdfinfo` and first-page text on 2026-11-22. Hashes identify bytes, not redistribution rights.

| File | Version read | SHA-256 | Pages |
|---|---|---|---|
| `noise-hypernetworks-arxiv-2508.09968.pdf` | arXiv v1, already stored; hash reconfirmed | `b14d6875a1511455848f912d438e8e79577194432e3d783e4914929fb8c69497` | (existing) |
| `golden-noise-arxiv-2411.09502v5.pdf` | v5, updated 2025-07-17 | `e005f2648779531f7d70b4344d8969f9644e42f5d47ca9c3b599bfeac2dbddc1` | 34 |
| `noise-refine-arxiv-2412.03895v1.pdf` | v1, 2024-12-05 | `5a189ee1e19b51fe16ee05bdf7f0960c7292a89f8f07b06e5f33c3cbfdc108ef` | 31 |
| `leno-arxiv-2611.06255v1.pdf` | v1, 2026-11-04 | `68024bb41b027ee992e09853dbb83938de4ed3aa89bad0588ea713f89b3cdbaa` | 25 |
| `noise-projection-arxiv-2510.14526v1.pdf` | v1, 2025-10-16 | `75fa28ba8305243d1fbc34fe631c579fedfccf8df4d1d92574ac118a5872e121` | 11 |
| `noisear-arxiv-2506.01337v1.pdf` | v1, 2025-06-02 | `13b1bcbb9df4afb2dcd018ccb73467c41b1836fdb4f52b3308e7510c5995aa74` | 20 |
| `zeno-arxiv-2605.11347v3.pdf` | v3, updated 2026-10-19. Unversioned PDF URL matched these bytes | `9daf41503edc411cb2745f6c46ef9747053112a526d068388bafa13c1511ffc0` | 25 |
| `adadiff-arxiv-2309.17074v3.pdf` | v3, updated 2024-08-16 | `100e2f0a9ae43bd9ac7ec97186cecba7c7dd6193c580e088792d6aaa90b68946` | 17 |
| `early-exit-diffusion-arxiv-2408.05927v1.pdf` | v1, 2024-08-12 | `7c1eb36bd01bf0421a6f1146dac85a62b800b5e1a695bf493ab4268825386a58` | 18 |
| `adaptive-diffusion-arxiv-2410.09873v1.pdf` | v1, 2024-10-13 | `31a4d1f4c3aeebaa067e6f8c23f1232150e0475cca459827ac46d671d02dc984` | 21 |
| `pondernet-arxiv-2107.05407v2.pdf` | v2, updated 2021-09-02 | `2562cc63cb06bcf474e98102ef2116df097df35d207ee6e4846b217694fc2dfb` | 16 |
