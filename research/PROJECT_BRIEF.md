# Research Project Brief: Learning Fast Initial Noise Optimization for Text-to-Image Diffusion Models

**Source:** User-provided research assignment (2026-11-19). This is the authoritative project scope unless the user changes it.

## Objective

Investigate whether iterative reward-based optimization of SD-Turbo's initial latent can be approximated by a learned prompt-conditioned mapper, preserving generation/alignment benefits while reducing per-image inference cost.

Given frozen generator \(G\), prompt \(p\), random initial latent \(z_T\), and a fixed ReNO teacher producing target \(z_T^*\), learn \(f_\theta(z_T,p)\mapsto \hat z_T^*\). Compare:

- **M1:** prompt-conditioned residual CNN, \(\hat z_T^*=z_T+f_\theta(z_T,p)\), supervised regression.
- **M2:** conditional VAE for \(\Delta z_T^*=z_T^*-z_T\), with conditional posterior/decoder and prior.
- **M3:** conditional diffusion model for \(\Delta z_T^*\), with inference cost measured across sampling step counts.
- **M4 (optional):** only if core deliverables and time permit.

All use the same frozen SD-Turbo FP16 model and matched generation configuration.

## Proposed data and split

Prompt source: T2I-CompBench Color, Shape, Texture categories; 40 unique prompts per category, 120 total. 12 independent noise seeds per prompt produce 1,440 candidate 
\((z_T,p,z_T^*)\) records. Prompt-disjoint split: 90 train prompts (1,080 records), 15 validation (180), 15 test (180), balanced by category. The test split is sealed from selection/tuning.

Before generation, save exact prompt text/IDs, category, split, seed values, teacher config, model revision, and any reward evaluator version. Validate there is no prompt paraphrase overlap across splits. Confirm whether official T2I-CompBench prompts or a selected 120-prompt subset is intended and document selection deterministically.

## Teacher and training protocol

Use SD-Turbo FP16 frozen. Generate teacher targets by a fixed ReNO-style reward optimization procedure. Assignment requires feasibility pilot and permits justified dataset reduction. Exact reward, ReNO implementation/version, optimizer, number of iterations, seed policy, latent parameterization, guidance, steps, scheduler, image size, reward scoring, and safety/quality constraints remain to be fixed before compute estimation is final.

## Evaluation requirements

1. **Noise mapping:** MSE of predicted optimized latent against teacher target; cosine similarity of predicted and teacher corrections. Specify aggregation over all latent elements/samples and stochastic mapper sampling procedure.
2. **Primary alignment:** Official T2I-CompBench attribute-binding evaluation using **Disentangled BLIP-VQA**, separately report Color, Shape, Texture using original scale and official scoring implementation. Do not substitute generic CLIP similarity. Validate prompt/image association and matched prompts/seeds.
3. **Image distribution:** FID against a documented real-image reference set, same implementation/preprocessing/reference distribution/sample count across methods. The 180 test generations are insufficient for reliable conventional FID; use a larger separate generation/reference protocol if feasible or clearly label exploratory uncertainty. FID is complementary, not alignment replacement.
4. **Main comparisons:** random noise, ReNO teacher, M1, M2, M3 (M4 optional); same frozen generator/config. Required table has noise MSE, official category scores, FID, and end-to-end generation time including mapping/teacher optimization plus SD-Turbo generation.
5. **Teacher improvement recovery:** \(100(R_m-R_r)/(R_t-R_r)\) only when teacher improves meaningfully over random, with consistent metric and evaluation set.
6. **Qualitative:** at least 12 representative matched prompt/original-seed comparisons: successes, failures, surprising differences.
7. **Efficiency:** mapping inference time, full generation time, ReNO time, mapper training time, teacher dataset construction time, peak GPU memory, consistent hardware/measurement procedure.

## Constraints and deliverables

- Duration: 7 days.
- Compute: one GPU, maximum 14 GB VRAM.
- Report: 6–8 page research-style report.
- Repository: implementations of M1–M3, training/inference, teacher prep, official benchmark integration, FID, configs, outputs, reproduction README, images/results and figure/table generation.
- Discussion: 20–30 minutes on choices, experiments, results, limits, improvements.
- No GPU/remote/paid workload until protocol, resource estimate, explicit user approval, and authorized access are confirmed.

## Key risks and decision gates

- **Teacher feasibility dominates:** 1,440 teacher optimizations plus reward-model scoring can exceed the schedule if each sample has many reward-gradient iterations or needs multiple candidate generations. Profile representative prompts/seeds first and estimate total as measured wall time per teacher pair × pair count, including retries/decoding/reward inference.
- **14 GB VRAM:** SD-Turbo FP16 may fit inference, but reward backpropagation through image/text reward networks and VQA/FID models can exceed 14 GB. Consider sequential offload, activation/memory optimization, lower resolution, or fewer teacher steps only if scientifically justified and documented. Measure peak memory for the full teacher pipeline, not only SD-Turbo inference.
- **Paired mapping is not necessarily single-valued:** multiple optimized targets can arise for the same prompt/noise depending on stochastic teacher choices; quantify teacher determinism and within-input variability. MSE regression can average modes and yield poor reward. CVAE/diffusion address conditional target distributions but require more training/inference.
- **Small effective sample:** 1,080 train pairs share only 90 prompts and 120 unique prompts overall. Avoid leakage and prompt overfitting; report prompt-level uncertainty, not only pair-level uncertainty.
- **Incomplete assignment details:** exact SD-Turbo checkpoint/scheduler settings, ReNO version/config/reward, mapper capacity/training settings, real-image reference dataset, official VQA evaluator dependencies/GPU needs, FID image counts, and time allocation across three methods remain unresolved.
- **Scope vs. duration:** required M1–M3, teacher data, official VQA, robust FID, and reporting may not all fit in seven days on a 14 GB GPU. Prioritize a minimal, preregistered core protocol and scale via pilot-informed decisions rather than silently omitting required analyses.

## Compute estimate status

Not yet final. Need primary-source/code audit and time/memory/storage measurements for (a) one teacher pair including ReNO reward gradients, (b) official BLIP-VQA per image, (c) one SD-Turbo generation, (d) each mapper training/inference, and (e) FID feature extraction. Then extrapolate with explicit pair/image counts, configurations, repeats, and safety margin; compare with seven-day budget and Kaggle/Vast runtime limits. Available Kaggle quota is not a project compute estimate. No paid or GPU run has been initiated.
