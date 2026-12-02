# Literature depth: InitNO, latent geometry, and Path 4

Checked 2026-11-22 against arXiv PDFs stored in `research/literature/papers/`. SHA-256 values identify those downloaded bytes. arXiv versions are not assumed byte-identical to CVPR, ICCV, NeurIPS, ICML, or AAAI proceedings. No mapper was trained and no image was scored for this note. Author-reported benchmark numbers are not copied and are not results of this project.

The machine-readable twin is `artifacts/pipeline_notebook_run/lit_depth_initno_path4.json`. The row-level source matrix is `research/literature/initno-path4-matrix.md`.

## Question

For a frozen one-step SD-Turbo generator, the teacher is ReNO: reward ascent on the initial latent, producing a selected \(z^\*\). Path 4 then trains a pooled prompted residual mapper and, on some branches, bounds the correction \(\widehat\Delta\). InitNO is the other well-known initial-noise optimizer, using attention response and conflict scores.

The comparison question is which constraint each method actually imposes, and whether any published method already amortizes InitNO or ReNO, clips a learned correction, or runs a trust region on diffusion latents. Published scores on other generators are not evidence about this teacher.

## What Path 4 computes

`src/path4_geometry.py` and `reports/path-4.tex` define the local method. This is a code description, not an experimental outcome.

- The mapper predicts a correction. Inference scaling is applied before any bound.
- `project` multiplies \(\widehat\Delta\) by \(\min(1, r/\lVert\widehat\Delta\rVert_2)\). The bound is a Euclidean ball on the correction, including the zero correction.
- The radial term is the mean squared gap between \(\lVert z+\widehat\Delta\rVert_2\) and \(\lVert z^\*\rVert_2\), divided by the train-only correction standard deviation, then divided by the latent dimension \(d\). It is added to normalized correction MSE.
- When a radius is used, it is a quantile of training teacher-correction norms. The checked-in `configs/path4_geometry.json` is the `baseline` branch, so the stored radial weight is not applied and training projection is off until a branch matrix is registered.
- There is no local reward model, no agreement ratio, and no radius update. The report cites Conn, Gould, and Toint for classical trust regions and states that this fixed-radius projection is not that algorithm. No open full-text PDF of that book is in the manifest.

Two consequences follow from the formulas alone. Matching \(\lVert z+\widehat\Delta\rVert_2\) to \(\lVert z^\*\rVert_2\) can hold while the direction of \(\widehat\Delta\) is wrong. The radius is a statistic of displacements \(\lVert z^\*-z\rVert_2\), so it is a different object from the Gaussian shell \(\sqrt{d}\) or \(\sqrt{d-1}\).

## Why these three are different baselines

| Role | What is changed | Constraint that is actually used | What would falsify using it as this baseline |
|---|---|---|---|
| InitNO | Parameters \((\mu,\sigma)\) of the initial Gaussian on multi-step SD 1.4. The optimized sample is \(\mu+\sigma\varepsilon\). | Attention losses plus \(\mathrm{KL}(\mathcal N(\mu,\sigma^2)\Vert\mathcal N(0,I))\), with published weights \(1\), \(1\), and \(500\). Valid noise is an early stop on two attention thresholds. | Treating InitNO's \(z\) as \(z^\*\). The objective, the update, and the generator differ. Attention maps are computed on the initial noise and the first denoising step, so the score is not a function of \(z_T\) alone. |
| ReNO teacher | The initial latent of a frozen one-step generator, including SD-Turbo, by reward ascent. | The paper maximizes \(K(\varepsilon)=(d-1)\log\lVert\varepsilon\rVert-\lVert\varepsilon\rVert^2/2\), the \(\chi\) log-density of the radius, citing Samuel et al. and Ben-Hamu et al. The appendix multiplies \(K\) by \(\lambda_{\mathrm{reg}}=0.01\). Gradient-norm clipping stabilizes the optimizer. The evaluated latent is the best reward point on the trajectory. | Treating \(K\) as Path 4's radial penalty. \(K\) pulls every optimized noise toward the same \(\chi\) mode \(\sqrt{d-1}\). Path 4 compares \(\lVert z+\widehat\Delta\rVert_2\) with \(\lVert z^\*\rVert_2\). |
| Path 4 | A learned residual \(\widehat\Delta(z,\text{prompt})\) trained toward the stored teacher latent. | Optional \(\ell_2\) ball on \(\widehat\Delta\), plus the radial penalty against the teacher latent's norm. | Reading the name "trust region" as Conn–Gould–Toint. The code has no model-agreement test. |

ReNO's main-text update adds \(K(\varepsilon)\) without a printed coefficient. The appendix writes \(\nabla[\lambda_{\mathrm{reg}} K(\varepsilon_t)+R_t]\) and sets \(\lambda_{\mathrm{reg}}=0.01\), with learning rate \(5\) for \(512\times 512\) models. A teacher definition has to pick one of those writings. The existing CLI-versus-paper reward-weight audit is unchanged by this note.

## Catalog, 2023–2026

Dates below are the arXiv version stamps on the downloaded PDFs unless a venue line was printed on that PDF or on a CVF/NeurIPS page opened for the citation.

### Attention and reference-set search

**InitNO** (Guo, Liu, Cui, Li, Yang, and Huang; arXiv:2404.04650v1, 6 Apr 2024; CVF records it as CVPR 2024). The cross-attention response score is \(1-\min_i\max A^c_{y_i}\), aggregated at \(16\times 16\), and the self-attention conflict score measures overlap of subject self-attention peaks. Thresholds in the experiments are \(\tau_c=0.2\) and \(\tau_s=0.3\). Optimization uses Adam at \(10^{-2}\), at most 50 steps and 5 resampling rounds, on Stable Diffusion v1.4 with guidance 7.5 and 50 denoising steps. The authors' stated reason for the KL term is that leaving the Gaussian yields distorted images. Code linked from the PDF: `https://github.com/xiefan-guo/initno`.

**Attend-and-Excite** is the parent of the response score. InitNO states that it moves the optimization from every denoising step into the initial latent so that a full update can be taken there. Attend-and-Excite remains a per-step latent edit, not an initial-noise-only method. Its PDF is already in the corpus.

**SeedSelect** (Samuel, Ben-Ari, Raviv, Darshan, and Chechik; arXiv:2304.14530v3, 27 Dec 2023). Gradient search over the seed using a small reference set, aimed at rare and structured concepts. ReNO's bibliography lists the paper as AAAI 2024. The downloaded PDF does not describe a \(\chi\)-ball or an attention partition.

### The \(\chi\)-norm lineage that ReNO uses

**Norm-guided latent exploration / NAO** (Samuel, Ben-Ari, Darshan, Maron, and Chechik; arXiv:2306.08687v3, 5 Nov 2023). The \(\ell_2\) norm of a standard Gaussian seed follows a \(\chi\) law and concentrates near \(\sqrt{d}\). The paper uses that fact for interpolation and centroids in seed space. It is the citation ReNO points to for preferring the norm likelihood over the full Gaussian likelihood. It does not run reward ascent.

**DOODL** (Wallace, Gokul, Ermon, and Naik; arXiv:2303.13703v2, 31 May 2023). Direct optimization of the initial diffusion noise with respect to a differentiable loss on the fully sampled image. ReNO calls this the introduction of the initial-noise optimization framework and reports that DOODL's multi-step backpropagation is too slow for routine text-to-image use. The venue is not printed on the first page read here.

**D-Flow** (Ben-Hamu, Puny, Gat, Karrer, Singer, and Lipman; arXiv:2402.14017v2, 21 Jul 2024; the PDF says ICML 2024). Source-point optimization through a frozen flow, for inverse problems. Equation (10) prints
\[
R=-\log p(r)=c+(d-1)\log\lVert x_0\rVert-\lVert x_0\rVert^2/2
\]
and calls \(R\) the negative log-likelihood of the \(\chi^d\) radius. Under the standard density \(p(r)\propto r^{d-1}\exp(-r^2/2)\), the negative log-density is \(c-(d-1)\log r+r^2/2\). The printed right-hand side is the log-density that ReNO maximizes as \(K\), with the opposite sign from that negative log-density. Use ReNO's \(K\) as the operational regularizer. Do not copy D-Flow's printed signs into a loss without checking an implementation. D-Flow also says that, in most of its experiments, the explicit regularizer was unnecessary.

**Direct Noise Optimization** (Tang, Peng, Tang, Hong, Wang, and Chang; arXiv:2405.18881v3, 2 Oct 2024). Optimizes injected noise along a multi-step sampler. The authors identify out-of-distribution reward hacking with noise that has left the high-probability region of the Gaussian, and they add a probability regularizer built from permutation-robust subvector tail probabilities, not an \(\ell_2\) ball on a residual.

### Test-time optimizers after InitNO

**Noise Diffusion** (Miao, Li, Wang, Zhang, Sun, Wang, and Zhu; arXiv:2411.16503v2, 27 Oct 2025; CVF records CVPR 2025). The paper's critique of InitNO is specific: attention maps carry limited information, and the search stays near its start. Their update is a forward noising step \(z'=\sqrt{1-\gamma}z+\sqrt{\gamma}\sigma\) with a score-dependent \(\gamma\), which they argue preserves an \(\mathcal N(0,I)\) marginal when both inputs are standard normal. Supervision is an LVLM yes/no probability. The project catalog already records the MIT repository and the absence of an SD-Turbo script. This is test-time search, not a trained mapper.

**Golden Noise / NPNet** (Zhou, Shao, Bai, Zhang, Xu, Han, and Xie; arXiv:2411.09502v5, 17 Jul 2025; CVF records ICCV 2025). A network maps a source noise and a text embedding to a target noise. Targets come from re-denoise sampling: DDIM or DPM inversion with a CFG-scale mismatch, then an HPSv2 filter. The authors describe the target as a small perturbation and build the network around singular-value prediction plus a text-conditioned residual. Reported generators are SDXL, DreamShaper-xl-v2-turbo, and Hunyuan-DiT. An appendix applies an SDXL-trained network, with the text embedding removed, to SD 1.4 and compares it with InitNO. That is a transferred model evaluated beside InitNO, not a network trained to imitate InitNO latents. It is also not `stabilityai/sd-turbo`.

**Collapse recovery** (Harrington, Koepke, Karthik, Darrell, and Efros; arXiv:2601.00090v2, 1 May 2026). Optimizes a batch of initial noises to increase set diversity on SDXL-Turbo and Flux.1 schnell. The norm penalty is the same \(K(\varepsilon)\) ReNO uses, cited to Samuel et al. and Ben-Hamu et al. The objective is diversity, not attribute binding and not a learned correction.

**MoNO** (Shi, Jin, Liu, and Gu; arXiv:2607.23937v1, 27 Jul 2026). Training-free diversity optimization on few-step distilled models. The feasible set is the sphere \(\lVert z\rVert_2=\lVert z^0\rVert_2\) intersected with a frozen high-frequency component, so only the low-frequency part moves, and it moves at fixed low-frequency norm. The authors explicitly prefer this hard set to a soft Gaussian penalty. Their ablations say that the norm constraint alone or the frequency constraint alone degraded quality in their runs. Those are author observations on their models.

**Prompt-residual seed shaping** (Yan et al.; arXiv:2511.07756v6, 11 May 2026, title *Determinism of Randomness*). Training-free. One high-noise prompt residual is projected tangentially to the current seed and the seed is retracted onto its original radius shell. An earlier HTML rendering of this identifier used a different title; the hashed file is v6 under the title above. The retraction preserves the sampled radius. It does not match a teacher latent.

**ZeNO** (J. Kim, H. Kim, Wang, and Ye; arXiv:2605.11347v3, 19 Oct 2026). Gradient-free, per-sample noise optimization for one-step generators, including SDXL-Turbo. After each update they re-normalize \(z\) to norm \(\sqrt{d}\) and call that projection a practical choice outside their formal proposition. LeNO cites this family as the search it amortizes. A title query for "ZeNO" on arXiv returned quantum-Zeno papers; the record above was identified from the local corpus, then checked in the PDF.

**FIND** (C. Chen et al.; arXiv:2407.19453v1, 28 Jul 2024). Policy optimization of a parameterized initial-noise distribution for text-to-image and text-to-video models. The "ratio clipping" in the abstract is a PPO-style clip on action-probability ratios. It is not an \(\ell_2\) projection of a latent correction.

### Learned maps that replace test-time search

**Noise Hypernetworks** (Eyring, Karthik, Dosovitskiy, Ruiz, and Akata; arXiv:2508.09968v1, already in the corpus). Residual \(x_0+f_\phi(x_0)\) on a frozen distilled generator, trained by reward tilting. The local PDF says the noise-space KL is approximated by an L2 penalty on the magnitude of \(f_\phi(x_0)\), under a Lipschitz argument. That penalty shrinks the correction. It does not project onto a teacher-correction quantile and it does not match \(\lVert z+\widehat\Delta\rVert\) to \(\lVert z^\*\rVert\). The training signal is the reward, not a stored ReNO latent. SD-Turbo is in scope for that paper; a numerical comparison with this project's teacher still requires a matched budget.

**LeNO** (H. Kim, J. Kim, and Ye; arXiv:2611.06255v1, 4 Nov 2026). Amortizes reward-guided initial-noise optimization with Local GRPO and scalar rewards. For Gaussian noise the transition is
\[
\mathcal T(z,a)=\lVert z\rVert_2\frac{z+a}{\lVert z+a\rVert_2}.
\]
The sphere is the anchor's own radius. A squared norm of the predicted residual mean upper-bounds a KL to the prior under that projection. Image experiments use SDXL-Turbo and SANA-Sprint. The paper contrasts itself with Golden Noise's offline pairs and with HyperNoise's differentiable rewards. It does not train against InitNO targets or against a stored ReNO trajectory.

**Noise Projection** (Tong et al.; arXiv:2510.14526v1, 16 Oct 2025). A learned module maps Gaussian noise, conditioned on text, to a refined noise, trained with VLM rewards. The authors say the projected noise may leave \(\mathcal N(0,I)\). "Projection" here is that learned map, not a Euclidean ball.

**NoiseAR** (Li et al.; arXiv:2506.01337v1, 2 Jun 2025). An autoregressive model predicts the parameters of a conditional initial-noise prior. The sample is drawn from that learned prior. This is amortization of a structured prior, not regression onto an optimized latent and not a norm constraint on a residual.

**NoiseRefine** (Ahn et al.; arXiv:2412.03895v1, 5 Dec 2024). Learns a residual from Gaussian noise toward inversion noise that can be denoised without classifier-free guidance. The paper locates the useful change in small low-frequency components. The demonstrated backbone in the abstract is Stable Diffusion 2.1. The residual is frequency-local. It is not a radius constraint and not a ReNO target.

**FreeInit** (Wu, Si, Jiang, Huang, and Liu; arXiv:2312.07537v2, 25 Jul 2024). Video diffusion. It adjusts the initial noise by mixing low-frequency content from a first denoising pass back into a fresh noise. Included so that "initialization" is not read as InitNO. Different modality and different operation.

### Trust regions and other projections that are easy to confuse with Path 4

**Trust Sampling** (W. Huang, Jiang, Van Wouwe, and Liu; arXiv:2411.10932v1, 17 Nov 2024; a NeurIPS 2024 proceedings abstract was retrieved for this title). At each diffusion time, several steps are taken on a proxy constraint. A trust schedule limits how many steps are allowed, and the loop also stops when the predicted noise norm exceeds a threshold \(\epsilon_{\max}\) estimated from unconstrained samples. That threshold is a manifold check on an intermediate \(x_t\). The schedule is the part that resembles a classical trust region: stop when the local proxy is no longer trusted. Path 4 has neither the schedule nor the predicted-noise test.

**Predict-Project-Renoise** (Rochman-Sharabi and Louppe; arXiv:2601.21033v2, 13 May 2026). Projects a denoised estimate under a constraint cost plus a quadratic proximity penalty, then reapplies the forward kernel. The paper discusses Huang et al.'s noise-norm stopping rule and argues that the expected norm is near \(\sqrt{d}\), not near 0. The algorithm name is not ReNO, and the projection is a constraint-sampling step on the clean estimate.

No retrieved paper applies the Conn–Gould–Toint loop (local model, predicted-versus-actual agreement, adaptive radius) to an initial diffusion latent or to a learned correction of one.

## Who does the four things the project asked about

| Question | What was found | What was not found |
|---|---|---|
| Amortize InitNO | Golden Noise evaluates a transferred NPNet beside InitNO on SD 1.4. The training targets are re-denoise pairs. | A network trained to reproduce InitNO's attention-optimized latents. |
| Amortize ReNO-style reward search | HyperNoise (reward gradients, soft L2 on the residual, SD-Turbo in scope). LeNO (scalar rewards, hard anchor-norm projection, SDXL-Turbo and SANA-Sprint). ZeNO is the per-sample gradient-free search LeNO cites, with a \(\sqrt{d}\) renorm. | Paired imitation of a stored ReNO trajectory, which is this project's teacher setup. HyperNoise's own paper distinguishes reward tilting from per-image optimization. |
| Project or clip a latent correction | LeNO and seed shaping retract onto the original radius. ZeNO renorms to \(\sqrt{d}\). MoNO stays on the original sphere and a low-frequency subspace. HyperNoise penalizes \(\lVert f_\phi\rVert\) softly. InitNO's KL constrains \((\mu,\sigma)\), not a residual. | A ball whose radius is a quantile of \(\lVert z^\*-z\rVert\), or a penalty that matches \(\lVert z+\widehat\Delta\rVert\) to \(\lVert z^\*\rVert\). |
| Trust region on diffusion latents | Huang et al. trust-schedule guided sampling, with a predicted-noise-norm stop. | An adaptive trust region on the initial latent or on a learned \(\Delta\). FIND's clip is a policy-ratio clip. |

Search scope for the negative cells: arXiv API lookups and title queries on 2026-11-22 for InitNO, Golden Noise, Noise Diffusion, LeNO, MoNO, FIND, DNO, D-Flow, Trust Sampling, norm-guided exploration, DOODL, FreeInit, Predict-Project-Renoise, and seed shaping; plus the PDFs already collected in this repository by the same day's HyperNoise pass (ZeNO, Noise Projection, NoiseAR, NoiseRefine). A query `ti:ZeNO AND noise` did not find ZeNO. A query for zeroth-order initial-noise optimization returned no entries. This is not a complete citation snowball of every InitNO follow-up.

`notebooks/research_complete/09_full_pipeline_human_readable.ipynb` assigns InitNO to `2406.07549` and ReNO to `2404.04650`. The arXiv records checked here are InitNO `2404.04650` and ReNO `2406.04312`. That notebook is not a citation source. What `2406.07549` is was not identified in this pass.

## Conflicts and open assumptions

1. **Printed \(\chi\) signs.** ReNO maximizes \(K\). D-Flow labels the same algebraic expression as a negative log-likelihood. Harrington et al. use \(K\) as the log-likelihood and penalize \(-K\). Implement the teacher from the pinned ReNO text and code, and record which one.
2. **Shell versus teacher radius.** \(\sqrt{d}\) (NAO, ZeNO) and \(\sqrt{d-1}\) (the maximizer of the printed \(K\)) are close at \(d=4\times 64\times 64\). Both are properties of the prior. Path 4's target norm is \(\lVert z^\*\rVert_2\), which moves only if the teacher latent moves. Agreement with the shell does not imply agreement with \(z^\*\).
3. **Generator mismatch.** InitNO's published setup is SD 1.4, 50 steps, guidance 7.5. Golden Noise's turbo model is DreamShaper-xl-v2-turbo. LeNO and ZeNO report SDXL-Turbo. SD-Turbo is a distilled SD 2.1 one-step UNet. A method that works on one of these is a candidate control, not a measured result on this checkpoint.
4. **InitNO hooks on SD-Turbo.** The scores need cross-attention and self-attention at the first denoiser evaluation. Whether SD-Turbo exposes the same \(16\times 16\) maps was not tested here. The existing implementation catalog already treats that port as new work.
5. **Best-point selection in ReNO.** The paper selects the highest-reward latent on the trajectory. Whether \(K\) enters that selection, as opposed to entering only the gradient, remains the open point in `research/literature/primary-source-audit.md`.
6. **Reward and metric overlap.** ReNO's rewards include ImageReward, which uses a BLIP-family backbone, and the planned alignment metric is BLIP-VQA. That overlap is a reason to keep the metrics separate. It is not a measured correlation.
7. **Noise Diffusion's marginal claim.** The forward step preserves \(\mathcal N(0,I)\) if the current latent is exactly standard normal and independent of the fresh Gaussian. After the first reward-driven choice of \(\sigma\), the latent is a selected vector. The authors' marginal argument should not be quoted as a theorem about the selected sequence without the selection rule in the hypothesis.

## Proposed checks

None of these have been run. Failure means the hypothesis is not supported on the predeclared split. It does not by itself crown another method.

1. **InitNO and ReNO select different latents.** On one shared prompt set and one generator, rank the two optimized noises by InitNO's score sum and by the pinned ReNO reward. The "same target" reading fails if the rank correlation is weak or if the attention-valid set and the reward-selected set disagree on held-out VQA. This does not require the mapper.
2. **Radial penalty against the unpenalized residual.** Train the same M1 with \(\lambda\in\{0, 0.1, 1\}\) after a train-only loss-scale check. The geometry hypothesis fails if radial error falls while held-out prompt-paired VQA does not, or if the penalized run loses VQA to \(\lambda=0\).
3. **Teacher-correction ball against the original shell.** At inference, compare no projection, the train-quantile ball on \(\widehat\Delta\), and a retraction of \(z+\widehat\Delta\) onto \(\lVert z\rVert_2\). Record clipping frequency, \(\lVert\widehat\Delta\rVert\), \(\lvert\lVert z+\widehat\Delta\rVert-\lVert z^\*\rVert\rvert\), cosine to the teacher correction, and VQA. A shell retraction that preserves VQA while destroying cosine to \(z^\*\) supports "prior geometry is enough for alignment" and weakens paired imitation. The opposite pattern supports keeping the teacher radius. Both patterns are informative. Neither is known.
4. **Soft L2 against the hard ball.** Compare HyperNoise's magnitude penalty, or a local \(\lVert\widehat\Delta\rVert^2\) penalty, with the hard quantile ball at matched latent MSE on the training objective. The hard ball is unsupported if the soft penalty matches its VQA at lower clipping.
5. **Do not promote a classical trust region without the missing pieces.** A Conn-style variant would need a local model of the latent loss or of the reward, an agreement ratio, and a radius update. The current Path 4 branches do not implement that. Running them and calling the result a trust region would mis-name the method.

Shared gates from the project brief still bind: frozen teacher, prompt-held-out official VQA, latent metrics beside image metrics, and a disclosed compute budget. Improved norm agreement with worse alignment falsifies the geometry hypothesis, as `reports/path-4.tex` already states.
