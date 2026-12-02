# Five report variants — assessment

**Date:** 2026-11-22. **Scope:** audit and a narrow text revision of the Learning Fast Initial Noise Optimization drafts. This note records hypotheses, protocol gaps, and blocked evidence. It does not add measurements.

No held-out VQA, FID, latency, memory, or qualitative panel is available for the shared study or for any path. CPU smoke directories exist and are labeled `synthetic_fixture_not_research`. Their runner status `complete` means a fixture finished, not that a research result exists. Numeric fields inside those JSON files are not study outcomes and are not copied here.

## Shared material through Main Results

All five drivers input the same body:

| Variant | File | What actually differs before Section 8 |
|---|---|---|
| 1 | `reports/variant-1-balanced.tex` | 11 pt, one column, “Balanced technical paper” |
| 2 | `reports/variant-2-columns.tex` | 11 pt, two columns, “Compact two-column study” |
| 3 | `reports/variant-3-spacious.tex` | one column, slightly looser headings and leading, “Spacious reading edition” |
| 4 | `reports/variant-4-editorial.tex` | small-caps section rules, centered title, “Editorial research article” |
| 5 | `reports/variant-5-annotated.tex` | 10 pt, wide right margin, one reading-guide margin note, “Annotated study notes” |

`reports/report-body.tex` is shared verbatim. Numbered structure:

1. Motivation and research question
2. Problem and fixed teacher, including the candidate four-reward ReNO objective
3. Candidate mapper implementations (shared FiLM CNN, M1 residual regression, M2 CVAE with a standard-normal prior, M3 conditional diffusion of corrections)
4. Data design and leakage controls (120-prompt plan; current split not approved)
5. Evaluation and uncertainty plan
   - 5.1 Paired image and latent comparisons
   - 5.2 Distributional quality and resource costs (FID caveats)
   - 5.3 Efficiency and qualitative protocol
   - 5.4 Main Results

Section 5.4 states that comparative outcomes are pending. Both result boxes are now explicitly **TBD/BLOCKED**. The shared box lists the five required result families (VQA, latent MSE/cosine, FID, cost, qualitative panels) and names no values. The path box points at that variant’s config and source file and refuses synthetic checks in `research/notes/kaggle-execution-log.md`.

Sections 6 (provenance and execution gates) and 7 (discussion) are also shared. Scientific divergence starts at Section 8, `\input{path-\variantnumber.tex}`, plus the path figure `reports/figures/research_path_N.pdf` and one path-specific bibliography item. The figure captions remain “conceptual only.”

The body already separates literature claims from project evidence: amortization is attributed to Noise Hypernetworks, the teacher is a candidate rather than a verified reproduction, and the prompt split is unapproved. That material was left in place.

## How to read hypotheses versus results

| Kind of statement | Where it lives | Status |
|---|---|---|
| M1–M3 objectives, teacher loss, evaluation plan | Shared body | Protocol description. Not a fitted model and not a score. |
| Section 8 mechanism claims | `reports/path-1.tex` … `path-5.tex` | Hypotheses. Each file now says so in the opening line. |
| Checked-in sweep rows | `configs/path*.json` | Candidate settings. A row is not a run. |
| `artifacts/kaggle_path{1..5}_cpu_smoke_v1/` | Local smoke downloads | `metrics.json` or `path5_results.json` label `synthetic_fixture_not_research`. Trial 0 only. **BLOCKED** as evidence. |
| Official VQA, recovery, FID, end-to-end latency, qualitative panels | Required by the assignment | **TBD/BLOCKED.** No accepted artifact path. |

Cross-path widths are not comparable: paths 1 and 4 use width 32; paths 2, 3, and 5 use width 16. Path 1 also uses batch size 2; the others use batch size 8.

## Path 1 — semantic token routing

**Hypothesis.** Masked cross-attention from spatial mapper features to frozen text tokens improves attribute binding relative to a pooled FiLM vector.

**Clarity.** The contrast with Attend-and-Excite is clear: that method edits generator attention; this one does not. The implementation is narrower than the old “one bottleneck or two resolutions” wording. `ConditionalCNN` stacks one or two blocks on the stride-two map only (`src/production_mappers.py`).

**Novelty.** Modest and local. Prompt-conditioned amortization already exists (Noise Hypernetworks). The testable increment is token routing versus pooled FiLM on the same teacher pairs.

**Testability.** Stage A is concrete: `src/token_routing.py` expands `configs/path1_semantic_routing.json` into three M1 trials (0, 1, and 2 routing blocks; token dimension 768; four heads; width 32; 20 epochs; one training seed). Stage B scales \(a \in \{0, 0.5, 1, 1.5\}\) are implemented in `stage_b_predictions` and are not training rows. The no-prompt control is a separate training run (`src/path1_routing.py`). Checkpoint selection in this runner is validation latent MSE. VQA selection is not registered in the config.

**Alignment.** Matches the code if “two blocks” means two attentions on one low-resolution grid. It does not match a claim that the runner already selects on attribute binding.

**Acceptance evidence still required.** Held-out official Disentangled BLIP-VQA by prompt and category, original-unit MSE, correction cosine with undefined-norm counts, synchronized latency, and peak memory, against identity, the teacher, pooled M1, M2, and M3, after the block count and scale are frozen. **TBD/BLOCKED.** Smoke: `artifacts/kaggle_path1_cpu_smoke_v1/` (synthetic).

## Path 2 — multiscale frequency

**Hypothesis.** Teacher corrections have usable spatial-frequency structure, so a coarse head plus a high-frequency residual can improve the alignment–cost trade-off.

**Clarity.** The revised text separates a fixed radial FFT mask from a Fourier neural operator. Bands are latent-grid diagnostics.

**Novelty.** Modest. The interesting piece is the paired coarse / multiscale / full-resolution comparison on one teacher, not spectral networks in general.

**Testability.** `configs/path2_sweep.json` contains 21 candidate trials: seeds 42–44, pool 4 and pool 2, and high-band loss weights 1 and 2 on the multiscale head only. Cutoff 0.125 is fixed. `src/path2_experiment.py` selects the minimum full validation latent MSE. The config itself says multiscale has roughly twice the parameters, so a matched-capacity claim would be false. The runner records band MSE, an identity baseline, and the training correction spectrum. It does not compute cosine or VQA.

**Alignment.** Pool 4 and pool 2 are the one-quarter and one-half grids described in the draft. The old “approximately matched parameters” sentence contradicted the config and was removed.

**Acceptance evidence still required.** Official VQA, correction cosine, peak memory, and synchronized end-to-end latency on the same pairs, with parameter counts reported. **TBD/BLOCKED.** Smoke: `artifacts/kaggle_path2_cpu_smoke_v1/` (synthetic, trial 0).

## Path 3 — adaptive refinement

**Hypothesis.** Extra mapper passes on hard inputs improve alignment at a fixed average inference cost, relative to fixed and random allocations with the same step distribution.

**Clarity.** Mapper passes are distinguished from ReNO reward updates. The risk head is a proxy for teacher-latent error, not for VQA.

**Novelty.** Adaptive computation is an old idea. The project-specific claim is whether a detached error head can route correction steps better than a matched random budget.

**Testability.** The module always unrolls four shared steps. `configs/path3_sweep.json` has four rows. Trial 0 is synthetic (width 4, two epochs). Trials 1–3 use width 16, risk weight 0.1, seeds 42–44, thresholds `{0, 0.05, 0.1, 0.2, 0.4, 0.8, 1.6, 100}`, and a mean-step budget of 2. One checkpoint is then scored at fixed 1, 2, and 4 passes, adaptive caps of 4 and 2, and histogram-matched random policies. Selection of the training checkpoint is four-step validation MSE, which can prefer the full unroll over the adaptive policy. That caveat is now in the draft.

**Alignment.** Matches `src/path3_refinement.py`. The risk target is \(\log(1+e)\) on detached states. Image metrics are outside this runner.

**Acceptance evidence still required.** Paired official VQA, latent MSE, correction-norm drift, risk calibration, step histograms, mean and tail latency, and peak memory against identity, the teacher, one-pass M1, fixed passes, and the random control. **TBD/BLOCKED.** Smoke: `artifacts/kaggle_path3_cpu_smoke_v1/` (synthetic). `run.json` there repeats the latent-MSE selection rule and the limitation that teacher MSE is not VQA.

## Path 4 — geometric trust-region

**Hypothesis.** A radial penalty and an \(\ell_2\) cap on the correction reduce harmful latent excursions while keeping alignment.

**Clarity.** The draft already denied that the projection is a classical trust region. The loss now matches the code: the latent-norm gap is divided by the train-only correction standard deviation, squared, averaged, and divided by the latent dimension.

**Novelty.** Low. This is a regularizer and a clip on M1. Norm matching does not identify a Gaussian or a correct direction.

**Testability.** Code supports branches `baseline`, `radial`, `trust`, and `combined`, with \(\lambda \in \{0, 0.1, 1\}\) as the intended penalty grid and training-norm quantiles 0.50 and 0.90 as the intended radii. The checked-in `configs/path4_geometry.json` is a single `baseline` record: stored `radial_weight` 0.1 is not applied, and `projection_training` is false. Scales `{0, 0.5, 1, 1.5}` are descriptive. Checkpointing uses validation record MSE at scale 1 and does not promote a scale or a radius. Width is 32, one seed (42).

**Alignment.** The previous equation omitted \(s_\Delta\). The previous sweep wording read as if the JSON already trained \(\lambda \in \{0, 0.1, 1\}\). Both are corrected. A real branch matrix is still unregistered.

**Acceptance evidence still required.** Prompt-paired VQA, MSE, cosine, radial error, clipping rate, correction norms, channel moments, latency, and memory against identity, the teacher, and M1–M3, after a penalty and radius are frozen on validation. **TBD/BLOCKED.** Smoke: `artifacts/kaggle_path4_cpu_smoke_v1/` (synthetic). `validation.json` notes that scale and branch are not auto-promoted.

## Path 5 — diversity-aware stochastic mixture

**Hypothesis.** A conditional mixture of diagonal Gaussians can represent useful correction variation without losing alignment at a one-draw budget.

**Clarity.** The identification problem is stated directly: one teacher target per input cannot establish same-input modes. Distinct seeds are different inputs.

**Novelty.** The weakest of the five as a new modeling claim. M2 and M3 are already stochastic maps. A mixture is a different conditional family, not evidence of teacher multimodality.

**Testability.** `configs/path5_sweep.json` has five rows, all seed 42 and width 16: \(K \in \{1,2,4\}\) with noise standard deviation 0.25 (variance floor \(0.0625\)), one draw, policy `first`; plus one M2 and one M3 trial (latent dimension 16, 100 diffusion steps, 4 sampling steps, one draw). Gate-balance and rank-loss weights are 0. `src/path5_compare.py` will select on group-mean latent MSE or on normalized log-likelihood, but the JSON does not name which, and it rejects ranked policies. A trained M1 row is absent; the identity latent MSE computed inside the evaluator is not a trained M1.

**Alignment.** The old text said “no reward-based best-of-\(K\)”, which remains true. It did not say that a latent-MSE ranker exists and is switched off, or that the selection metric is still unregistered. Those limits are now in the draft.

**Acceptance evidence still required.** A predeclared selection metric, then likelihood, component usage, within-input diversity, MSE, cosine, and official VQA against identity, the teacher, a trained M1, sampled-prior M2, and M3. **TBD/BLOCKED.** Smoke: `artifacts/kaggle_path5_cpu_smoke_v1/` (synthetic). Repeated teacher draws of the same \((p, z)\) are a separate, unapproved protocol.

## Section 8 angles

- **Path 1 — token routing.** Tests whether masked attention to frozen text tokens, on the stride-two map, beats pooled FiLM for attribute binding. Scale \(a\) is inference-only. Current checkpoints use latent MSE; VQA acceptance is blocked.
- **Path 2 — frequency split.** Tests whether a quarter- or half-resolution low band, plus an optional high-band residual, is enough of the teacher correction to improve the alignment–cost trade-off. Capacity is intentionally unmatched. Image metrics are blocked.
- **Path 3 — adaptive passes.** Tests whether a detached error head can spend a mean budget of about two mapper steps better than fixed 1/2/4 and a histogram-matched random policy. Four-step MSE checkpointing can favor the full unroll. VQA is blocked.
- **Path 4 — radial geometry.** Tests whether a norm penalty and an \(\ell_2\) ball keep corrections near the teacher radius without losing alignment. The checked-in config is baseline only, so the penalty is off until a branch matrix is registered. Image metrics are blocked.
- **Path 5 — one-draw mixture.** Tests whether \(K\in\{1,2,4\}\) diagonal components help at a single unranked draw. The ranker is off, the selection metric is not frozen, a trained M1 row is missing, and one target per input cannot identify extra modes. Image metrics are blocked.

## Text changes made

Shared results boxes and the discussion cross-reference in `reports/report-body.tex` now say TBD/BLOCKED and point at the variant’s config and source. Each `reports/variant-*.tex` defines those two paths. Each `reports/path-*.tex` keeps its hypothesis, risks, and citation, and now has an explicit method change, parameter sweep, and acceptance-evidence paragraph aligned with the files above. No result numbers were inserted.

`pdflatex` completed two passes for all five variants (variant 2: 7 pages; the others: 8). Build PDFs and logs were removed afterward. Variant 2 has underfull lines in the narrow columns; there were no undefined citations and no overfull boxes on the second pass.
