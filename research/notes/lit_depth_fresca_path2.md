# Literature depth: FreSca-style frequency scaling and Path 2

Checked 2026-11-22. Primary PDFs are under `research/literature/papers/`. The row-level source table is `research/literature/fresca-path2-matrix.md`. Machine-readable copy: `artifacts/pipeline_notebook_run/lit_depth_fresca_path2.json`.

## Question

Path 2 asks whether a teacher correction \(\Delta\) on the latent grid has frequency structure that a mapper can exploit. The architecture under test is a fixed radial FFT split: a pooled coarse CNN whose output is kept only in the low band, plus a full-resolution CNN whose output is kept only in the complementary high band. The hope is empirical and local to the teacher pairs. It is a hard mask around spatial CNNs.

FreSca is the published method people will reach for as the frequency baseline. The literature question is what FreSca actually shows, which nearby papers touch noise or residuals, and which comparison would test Path 2's inductive bias.

## What Path 2 is, from the local code

`src/path2_experiment.py` defines the bands. `bands` takes a real tensor, applies an orthonormal 2D FFT, and keeps coefficients whose `fftfreq` radius satisfies \(f_y^2 + f_x^2 \le \mathrm{cutoff}^2\). The low part is the real part of the inverse FFT. The high part is the input minus that low part. `cutoff` is in cycles per latent pixel and must lie in \((0, 0.5)\). The module docstring says these bands are latent-grid diagnostics, not perceptual or image frequency.

`Path2Mapper` has three kinds:

- `single`: one conditional CNN, no band mask.
- `coarse`: adaptive average pool, CNN, bilinear upsample, then the low band only.
- `multiscale`: that low band plus the high band of a second full-resolution CNN.

The training loss splits the prediction error with the same mask and uses `low + high_weight * high`. `high_weight` reweights the loss. It does not scale the residual that is added back to \(z\).

The registered hypothesis in `research/notes/future-gpu-run-matrix.md` is that this split can improve the cost–alignment frontier, with the rival that the low band is irrelevant or that useful detail is discarded. Image metrics are a later, separate measurement. CPU fixture runs are marked synthetic.

## FreSca

**Bibliographic record.** Chao Huang, Susan Liang, Yunlong Tang, Jing Bi, Li Ma, Yapeng Tian, and Chenliang Xu. "FreSca: Scaling in Frequency Space Enhances Diffusion Models." arXiv:2504.02154v3 [cs.CV], 29 May 2025. Versions on the abs page: v1 2 Apr 2025, v2 23 May 2025, v3 29 May 2025. The abs page lists license CC BY 4.0 and no journal reference. The local PDF is 22 pages, SHA-256 `300f54d9c411b7a4e7d1731f0988ccf0e713f789b90433acaadddc6a41ba71ac`. Affiliations on the PDF: University of Rochester, HKUST, UT Dallas.

**Project page.** https://wikichao.github.io/FreSca/ was fetched the same day. It describes the same procedure: FFT of \(\Delta\epsilon_t\), scale \(l\) on low frequencies and \(h\) on high frequencies, inverse FFT, then the usual sampler update. The page headline uses the extra phrase "Unveiling the Scaling Space in Diffusion Models," and the author list on that page omits Jing Bi. Because an arXiv PDF exists, no project-page-only bibliography file was saved.

**Code pin.** `core/fresca.py` at https://github.com/WikiChao/FreSca commit `02e1939d8d697e66fa7ae3d9e7461aefef0bbd86` (31 May 2025, blob `c6358fcee9e80a6e438a0b342481ea96d3d21ba2`). This session did not re-read a GitHub LICENSE file. A local catalog note from the same day records the repo license as MIT. The arXiv license field and that catalog entry are different, and this note does not resolve the dual-license question.

### How the paper says frequency scaling works

Classifier-free guidance is written

\[
\epsilon_t = \epsilon_\theta(x_t, t) + \omega\,\Delta\epsilon_t,
\quad
\Delta\epsilon_t = \epsilon_\theta(x_t, c, t) - \epsilon_\theta(x_t, t).
\]

FreSca replaces \(\Delta\epsilon_t\) by

\[
\widehat{\Delta\epsilon_t}
= \mathcal{F}^{-1}\big(l\, M_l \odot U_t + h\, M_h \odot U_t\big),
\]

where \(U_t = \mathcal{F}(\Delta\epsilon_t)\). The low mask is a disk: 1 when \(\sqrt{k_x^2+k_y^2} \le R_c\). The high mask is its complement. Two cutoff rules set \(R_c\):

1. Spatial ratio: \(R_c = r_0 \min(H/2, W/2)\), with \(r_0 \in [0,1]\).
2. Energy: the smallest radius whose disk holds at least a fraction \(r_0\) of \(\sum |U_t|\). The sum is over Fourier bins inside the disk. It is an L1 magnitude, not power.

\(l = h = 1\) is exactly CFG. The running qualitative recipe is \(h > 1, l = 1\) to emphasize detail. The supplement, as printed in v3, says \(h = 1.5\) sharpens, \(h = 4\) is artifact-prone, and a later paragraph says photographic realism sat near \(h \in [1.5, 2.5]\) while \(h > 3\) is described as stylized. Those are author observations from their figures.

Their representation study, on SDXL, applies low-pass or high-pass filtering with \(r_0 = 0.5\) to \(x_t\), \(\epsilon_t\), and \(\Delta\epsilon_t\). The paper's claim is that filtering \(\Delta\epsilon_t\) is the semantically useful intervention. That claim is supported by their visualizations and by a time-averaged, per-channel min-max plot. It is not a theorem. They also report that \(\Delta\epsilon_t\) moves from a low-pass spectrum early in denoising toward a flatter spectrum later, with growing magnitude. That description is about multi-step CFG trajectories.

### Where they apply it

| Setting | Model | What is scaled | Reported control | Evidence in v3 |
|---|---|---|---|---|
| Text-to-image | SDXL (U-Net) and SD3 (MM-DiT) | \(\Delta\epsilon_t\) | \(h = 1.5\), energy cutoff \(r_0 = 0.9\) | Figure 7 and the cutoff ablation in Figure 8. Main text gives no FID, CLIP, or GenEval number for this task |
| Depth | Marigold, a Stable Diffusion U-Net fine-tune | \(\epsilon_t\), because they say Marigold uses \(\omega = 1\) and the conditional branch only | \(h > 1\), \(l = 1\) | Table 2 |
| Editing | Edited-Friendly DDPM Inversion and LEdits++ | guidance residual | \(\omega = 15\), \(l = 1\), \(h = 1.2\) and \(h = 2.0\), spatial cutoff radius 20 | Table 3 |
| Video | VideoCrafter2 | high-frequency part of the predicted noise | qualitative | Figures 1 and 12 |

SD-Turbo does not appear in the v3 text. The local audit in `research/literature/literature-review.md` (card accessed 2026-11-19) says the SD-Turbo card example is one step at guidance 0. That audit was not repeated in this pass. Under that setting there is no conditional-minus-unconditional difference for FreSca's Eq. 4 to scale. Marigold is the paper's own example of the fallback: scale \(\epsilon_t\) itself when the unconditional branch is absent. That fallback is still an inference edit of a multi-step denoiser prediction, which is a different object from a one-step distilled initial latent.

### What the printed numbers support

Table 2, AbsRel lower-better and \(\delta_1\) higher-better, as printed:

| Method | Ensemble | DIODE AbsRel / \(\delta_1\) | KITTI AbsRel / \(\delta_1\) | ETH3D AbsRel / \(\delta_1\) |
|---|---|---|---|---|
| Marigold | no | 31.0 / 77.2 | 10.5 / 90.4 | 7.1 / 95.1 |
| Marigold | yes | 30.8 / 77.3 | 9.9 / 91.6 | 6.5 / 96.0 |
| Marigold + FreSca | yes | 30.2 / 77.8 | 9.8 / 91.7 | 6.4 / 95.9 |

The caption says FreSca consistently improves indoor and outdoor results, and the prose says it outperforms Marigold with or without ensemble. The table prints a FreSca row only for the ensemble setting. On ETH3D, \(\delta_1\) moves from 96.0 to 95.9. AbsRel gains are 0.6, 0.1, and 0.1 on the printed scale. These are the paper's numbers. They are small, and one printed cell goes the other way.

Table 3, as printed:

| Method | FID-30k | CLIP-text (%) | Success (%) | Quality |
|---|---|---|---|---|
| Edited-Friendly DDPM | 255.5 | 31.35 | 75.0 | 4.23 |
| that method + FreSca | 253.4 | 31.54 | 80.0 | 4.18 |
| LEdits++ | 255.3 | 31.08 | 72.5 | 4.08 |
| LEdits++ + FreSca | 255.0 | 31.34 | 72.5 | 4.18 |

The prose says FreSca boosts CLIP-text and reduces FID. Those two columns move in that direction, by 0.2–2.1 FID and 0.19–0.26 CLIP-text points. Success is unchanged for LEdits++. Quality falls for the DDPM inversion row and rises for LEdits++. The header says FID-30k. This note does not re-derive the reference set, so the absolute level near 255 is not interpreted.

Text-to-image "better prompt fidelity" on SDXL and SD3 is an author reading of Figures 7 and 8. v3 does not attach a table to that claim.

The conclusion says future work could explore learned control strategies. FreSca does not train a mapper.

### Paper operator and released code

The paper's mask is a Euclidean disk, and its energy rule accumulates 2D magnitude inside growing radii. The pinned `Fourier_filter` builds a square of half-width `freq_cutoff` (default 20) on the fftshifted grid and fills that square with `scale_low` (default 1.0) and the outside with `scale_high` (default 1.5). `frequency_filter` estimates the cutoff from a cumulative sum along the central row and central column, starting at the left or top edge of the shifted spectrum, with default threshold 0.2, then calls the square filter. That is not Eq. 7, and the default threshold is not the paper's text-to-image \(r_0 = 0.9\).

The editing experiment's "spatial cutoff radius of 20" uses the same integer as the code default. A disk of radius 20 and a square of half-width 20 are still different masks. A Path 2 control that calls `Fourier_filter` should be labeled as the GitHub square operator. A control that implements Eqs. 5–7 should be labeled as the paper operator. On a 4×64 latent, half-width 20 around the center covers a large fraction of the 64-bin spectrum, so the code default is a mild high-band tweak, not a quarter-band split. Path 2's sweep cutoff of 0.125 cycles per pixel is a different parameterization: `fftfreq` already uses cycles per sample, with Nyquist at 0.5. FreSca's \(r_0 = 0.5\) means half the index-radius to Nyquist, which is 0.25 cycles per sample if the disk is centered in the usual DFT grid. Those two numbers should not be copied across.

## Nearby frequency and residual papers, 2022–2026

The search was for frequency-domain diffusion, latent-band edits, and spectral guidance aimed at noise or residuals. Full texts below were read from the downloaded PDFs or, where noted, from the arXiv HTML.

**Inference plugins on a diffusion tensor.**

- FreeU scales U-Net backbone features and, in Fourier space, multiplies skip features by \(s_l\) inside a radius and by 1 outside. The stated aim is to keep backbone semantics and restore texture. Targets named in the abstract include Stable Diffusion, DreamBooth, ModelScope, Rerender, and ReVersion. This is the closest pre-FreSca inference FFT. It edits decoder features during sampling.
- FreeInit iterates a 3D FFT on video latents: low frequencies stay with the current initial noise, high frequencies are replaced by a fresh Gaussian, then DDIM runs again. The claim is a train–test gap in the spectrum of the initial noise, and a large role for its low frequencies. No trained mapper.
- FlexiEdit separates a DDIM latent with Gaussian low- and high-pass filters and reduces high-frequency content in the region being edited, then re-inverts. The README targets recorded in the local catalog are SD 1.4, 1.5, and 2.1. The filter is soft and masked, and the tensor is an inversion latent.
- FreeDiff truncates frequencies of editing guidance over time. The authors' project page says the paper is in ECCV 2024. The mechanism is training-free guidance editing. The cited reason is the usual coarse-to-fine denoising schedule, which they argue dumps too much low-frequency change into early edit steps.
- FouriScale, ScaleCrafter, and DiffuseHigh attack high-resolution extrapolation. FouriScale low-passes dilated convolution kernels. ScaleCrafter re-dilates kernels. DiffuseHigh uses a wavelet approximation as structure guidance while denoising an upsampled latent. They are spectral or multiscale, and they do not predict a teacher correction.

**Training-time frequency bias, still not a Δ head.**

- Jiralerspong et al. put a frequency weight, including hard band-pass masks, on the Gaussian that corrupts data during diffusion training. The PDF header says the DeLTA and FPI workshops at ICLR 2025. The inductive bias is in the forward process of the generative model.
- Falck et al. argue that white-noise DDPM destroys high frequencies earlier, then study an equal-SNR forward process. Their experiments are about generation quality of frequency bands, including FID on imaging benchmarks. They retrain or redesign the diffusion process.
- WaveDiff (2023) trains a generator on wavelet subbands. \(f\)-DM (2022 preprint) lets the diffusion mean be a blur, a downsample, or a learned transform. Both are generators, not post-hoc residual editors.

**Learned noise or residual predictors.**

- NoiseRefine (Ahn et al., arXiv:2412.03895v1) trains a one-step network to map Gaussian initial noise to a "guidance-free" noise. The PDF's experiment section uses Stable Diffusion 2.1, with prompts from MS-COCO and Pick-a-Pic and scores that include PickScore, HPSv2, an aesthetic score, ImageReward, and CLIPScore. Section 3 and the appendix use a 2D FFT to compare initial and refined noise. The printed finding is that the useful change is small and concentrated at low frequency. One diagnostic replaces radial bands of the initial noise with the refined noise, with the frequency radius normalized to \((0,1)\), and reports that the band \((0, 0.1)\) carries the visible effect. Another diagnostic low-passes the refined noise. The FFT is an analysis and a transplant test. The trained architecture described in the method section is a single-step network, not a coarse head plus a detail head behind fixed masks.
- Resolution chromatography (Hwang, Park, and Jo, arXiv:2401.10247v1) decomposes the CFG term by repeated downsample and upsample and also trains a residual noise predictor. The residual loss asks the network to predict the part of the noise that downsample-upsample removes. Their upscaling demonstration starts from a 32×32 CelebA model. This is a learned residual, and the bands are resolution levels from pooling. There is no FFT mask in that construction. Their CFG decomposition is conceptually close to FreSca's interest in \(\Delta\epsilon\), with a different partition.
- Golden Noise / NPNet (Zhou et al., arXiv:2411.09502v5; ICCV 2025, pp. 17688–17697 on the CVF page) learns singular values of the initial noise plus a text-conditioned residual through a Swin-Tiny branch. A full-text search of v5 found no "Fourier" and no "FFT". The first-page examples name SDXL, Hunyuan-DiT, and DreamShaper-xl-v2-turbo.
- Noise Hypernetworks (Eyring et al., arXiv:2508.09968v1, already local) amortizes test-time noise optimization. A full-text search found no "Fourier", "FFT", or "frequency".

Li et al., ICLR 2021, learn complex multipliers on retained Fourier modes of a PDE operator. Path 2's mask is a fixed real disk, and the trainable maps are spatial CNNs. Calling Path 2 a Fourier neural operator would misstate both the parameterization and the task.

## Did anyone put FFT bands inside a learned noise mapper?

Inside this search, no. The positive statement that can be sourced is narrower.

NoiseRefine is the paper that both learns a noise map and then cuts that map with radial FFT bands. The bands explain a trained mapper. They are not the mapper's inductive bias. Resolution chromatography learns a residual noise predictor on pooling bands. Golden Noise and Noise Hypernetworks learn noise maps without a Fourier operator in the texts searched. FreSca, FreeU, FreeInit, FlexiEdit, and FreeDiff apply spectral edits at inference and do not train the editor. FreSca's last paragraph lists learned spectral control as future work.

Absence from this search is not a proof that no such paper exists. The queries were FreSca and its follow-ups, frequency-domain diffusion from 2022 through 2026, and learned noise mappers (NoiseRefine, Golden Noise, Noise Hypernetworks, resolution chromatography) with a full-text pass for Fourier and FFT.

## Why FreSca is the comparison, and what it cannot decide

FreSca is the right citation for the hypothesis that a residual-like diffusion tensor can be worth splitting by frequency. The authors' best-supported version of that hypothesis is: on multi-step SDXL, the CFG difference \(\Delta\epsilon_t\) is a more interpretable place to low-pass or high-pass than \(x_t\) or \(\epsilon_t\), and a separate high-band gain can change detail. SD3, Marigold, two editors, and VideoCrafter2 are transfer demonstrations. The quantitative transfers are small, mixed on secondary columns, and partly qualitative.

Path 2 asks a different question: whether forcing a learned correction to be a sum of a pooled low-band head and a full-resolution high-band head improves imitation of the teacher \(\Delta\) at a given cost. FreSca does not train that head, does not see the teacher pairs, and does not run the guidance-0 one-step generator used in this project. A win for FreSca on SDXL does not establish that the teacher \(\Delta\) is band-limited. A loss for Path 2 would not refute FreSca's inference plugin.

The clean baseline split is:

1. **Plugin control.** Take the unconstrained `single` mapper and apply either the paper disk (Eqs. 5–7) or the pinned GitHub square filter to its \(\Delta\), with \(l\) and \(h\) chosen on training or validation only. This copies FreSca's operation onto the tensor Path 2 actually owns.
2. **Architecture control.** Compare `single`, `coarse`, and `multiscale` at matched seeds, with parameter count and measured updates recorded. `high_weight` stays a loss weight and is reported as such. This is the inductive-bias test.
3. **Diagnostic before either control.** On training pairs only, plot the radial energy of the teacher \(\Delta\). NoiseRefine's band transplant is the template: swap or keep one radial band and see which band carries validation error. Fit the cutoff on training only.

Failure rules already implied by the local protocol, restated against this literature:

- If training \(\Delta\) energy is spread across radii, or if validation error after a low-band-only reconstruction stays large, the coarse head is the wrong bias. Stop treating FreSca's \(h=1.5\) recipe as evidence about that \(\Delta\).
- If `multiscale` does not beat `single` on validation MSE at matched measured cost, the extra head has not earned the constraint. A later VQA gain would be a new claim and needs its own split.
- If the plugin control matches `multiscale`, the useful degree of freedom is a gain, which is FreSca's actual method, and the hard mask is unnecessary.
- Porting FreSca's CFG hook onto a guidance-0 SD-Turbo sampler as if \(\Delta\epsilon_t\) existed would test a different, and in that configuration empty, intervention.

## Open assumptions

- Latent-grid radial frequency in a 4×64 VAE latent is not image frequency. FreSca's own Figure 2 says latent high frequencies remain semantic at cutoffs where pixel high frequencies have already vanished. Path 2 should keep that distinction in any write-up.
- Teacher \(\Delta\) from reward optimization need not share the spectrum of CFG \(\Delta\epsilon_t\). That equivalence is untested.
- The GitHub square filter and the paper disk are both "FreSca" in casual citation. Experiments have to name which one.
- Table 2's "with or without ensemble" sentence is stronger than the printed FreSca rows. Cite the table.
- Venue status: FreSca, FreeU, FreeInit, FlexiEdit, FouriScale, ScaleCrafter, and resolution chromatography were not given a proceedings venue by the PDF stamps or abs pages read here. FreeDiff's ECCV 2024 claim is from the authors' project page. Golden Noise's ICCV 2025 claim is from the CVF open-access record. The frequency-bias paper's workshop status is printed on its PDF. FNO's ICLR 2021 status is printed on its PDF.
