# Assignment source record

- **Title:** Learning Fast Initial Noise Optimization for Text-to-Image Diffusion Models
- **Source:** User-provided assignment in Cursor chat, 2026-11-19.
- **Duration/compute constraints:** Seven days; one GPU, maximum 14 GB VRAM.
- **Required methods:** prompt-conditioned residual CNN, conditional VAE, conditional diffusion, all trained against fixed ReNO-optimized initial-noise targets for frozen FP16 SD-Turbo.
- **Data design:** 120 prompts (40 each Color/Shape/Texture) × 12 initial-noise seeds = 1,440 pairs; prompt-disjoint balanced split 90/15/15 prompts.
- **Primary alignment metric:** Official T2I-CompBench Disentangled BLIP-VQA, category-specific scores on original scale.
- **Other required evaluation:** noise MSE/correction cosine, complementary FID using documented real reference data (180 test images explicitly insufficient for reliable conventional FID), matched baselines, end-to-end timing, peak memory, 12 qualitative examples, teacher improvement recovery.
- **Deliverables:** 6–8 page report, reproducible code/repo and artifacts, technical discussion.
- **References provided by assignment:** ReNO arXiv:2406.04312; Noise Hypernetworks NeurIPS 2025; T2I-CompBench GitHub `Karine-Huang/T2I-CompBench`; SD-Turbo Hugging Face `stabilityai/sd-turbo`.
- **Integrity note:** This chat assignment is saved as the source of scope. The research proposal previously discovered is not the relevant project; OpenGAN is explicitly irrelevant.

## Explicit unresolved questions from assignment

1. Exact ReNO code revision and full teacher optimization/reward configuration.
2. Which 120 prompts and exact prompt-disjoint selection/seed manifest.
3. SD-Turbo checkpoint revision, inference steps, scheduler, CFG, image dimensions, latent representation.
4. Mapper architectures, text conditioning/tokenization, training objectives/regularization, optimizer/epochs, tuning budget/seeds.
5. Exact official T2I-CompBench VQA code/version and evaluator/environment requirements.
6. FID reference dataset, split, image count, permission/access, preprocessing, generated sample size.
7. Whether Kaggle notebooks/quotas have persistent storage/runtime limits relevant to retention and orchestration.
8. Which tasks must run within the seven-day deadline versus follow-up work.
