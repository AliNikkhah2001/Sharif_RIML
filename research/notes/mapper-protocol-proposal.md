# Proposed mapper protocol (not yet approved)

Planning recommendations for M1–M3; no GPU run or actual teacher-data training has occurred. Align implementation with the supplied assignment and use identical teacher pairs.

## Data controls

- Split exact prompts before generating teacher targets: 90 train / 15 validation / 15 test, balanced across categories; record exact text, IDs, split, seeds, checkpoint revisions, and teacher configuration in a manifest.
- Use prompt-disjoint tuning; fit all statistics on training only; test prompts sealed from architecture, hyperparameter, checkpoint and threshold selection.
- Report prompt-level uncertainty/bootstrap because 180 test seed-pairs are clustered within only 15 prompts (5/category under balanced split).
- The 12 pairs per prompt have distinct initial latents. They do not measure repeated teacher target variability for the same input; if ReNO stochasticity/repeatability is studied, budget it as a separately declared pilot, not implied data.

## Shared conditioning and target

Use pinned SD-Turbo tokenizer/text encoder in frozen mode, with consistent tokenization/truncation for all models. Pool token embeddings to a fixed prompt vector and project to FiLM scale/shift at CNN/U-Net blocks. Predict correction Δz = z_T* − z_T, then form ẑ_T* = z_T + Δẑ. Confirm latent dimensions, scaling, and pipeline convention from pinned checkpoint before training; expected 4×64×64 is not a substitute for verification.

## Candidate architectures/objectives

| Method | Draft design | Objective/inference |
|---|---|---|
| M1 | Compact multiresolution residual CNN, 3×3 convs, GroupNorm, prompt FiLM; avoid full-resolution attention unless profiled | Supervised correction MSE, normalized with train-only statistics; one forward pass. Report MSE in original latent units and correction cosine. |
| M2 | Conditional encoder sees (z,p,Δz); decoder sees (z,p,u); choose and specify either standard-normal prior or learned conditional prior p(u|z,p); similar compact FiLM CNN | Reconstruction + KL to the declared prior, with a predeclared warm-up/capacity schedule. Report deterministic prior-mean and stochastic prior-sample results distinctly. The existing synthetic smoke test only exercises a standard-normal prior and does not validate a learned conditional prior. |
| M3 | Compact conditional noise/velocity-prediction U-Net over correction, timestep conditioning, same prompt FiLM | Diffusion objective with fixed schedule; train over sampled timesteps. Measure 1/2/4/8 sampler-step quality/latency, not just best-quality slowest result. |

These designs are recommendations only; widths, text embedding choice, loss scales, optimizer, epochs and hyperparameter budget require final configuration. Do not add image reward losses without explicitly changing the supervised question and approval.

## Selection and evaluation

- Predeclare checkpoint choice (e.g., best validation correction MSE); validation image metrics only as secondary diagnostics if evaluator budget permits.
- Evaluate random, ReNO target, M1, M2, M3 on the same held-out prompts and initial seeds with same frozen SD-Turbo settings. Keep image/prompt mapping stable; run official T2I-CompBench Disentangled BLIP-VQA category-by-category on original scale.
- Keep noise MSE and correction cosine, official category scores, FID (only once reference distribution and sample count are fixed), mapper time vs end-to-end generation time, teacher/training time, and peak memory separately reported.
- Treat 180 images as inadequate for reliable conventional FID; if a larger, documented FID plan cannot fit, label not completed/exploratory rather than representing it as dependable.
- Choose at least 12 qualitative matched examples using a declared rule before viewing test outputs; include successes/failures and all categories.
- Interpret Recovery only if teacher gain over random is meaningful on the same metric/evaluation subset.

## Seven-day constraint

Full teacher is the limiting unknown and already has a published 15 GB/20 s-per-pair reference (about 8 GPU-hours for 1,440 on A100, before overhead); target memory is at most 14 GB. The full data stage is blocked until an exact-config feasibility pilot passes. Then profile one training batch and evaluator throughput, estimate against remaining provider quota/time, and preserve recovery/report/artifact-transfer time. Do not claim runtime without measurement on selected hardware.
