# Follow-up 2 for Ali: repos, code, and a bug-vs-method decision protocol
Prepared by Scarlett, 2026-12-03 (UTC+3:30). Everything below was opened this session. Repos were shallow-cloned to `/workspace/ali-repos/` and the files named were read. Report numbers are quoted from the 2026-12-02 draft; **[derived]** = my arithmetic. **[unverified]** = not confirmed from a primary source. I have not seen Ali's code, so nothing below asserts what his code does. "Report says" means his PDF.

---
## 1. Repos opened and what their code actually does

| Repo | License | Last commit | Released | Key files read |
|---|---|---|---|---|
| [ExplainableML/HyperNoise](https://github.com/ExplainableML/HyperNoise) | MIT | 2025-12-05 (9c9e7d8) | Training code for SD-Turbo / SANA / FLUX. Weights only for SANA-Sprint ([HF adapter](https://huggingface.co/lucaeyring/HyperNoise_Sana_Sprint_0.6B)); **no SD-Turbo weights** | `main.py`, `training/trainer.py`, `models/utils.py`, `models/RewardStableDiffusion.py`, `training/prompt_dataset.py`, `scripts/sd-turbo_hypernoise.sh`, `arguments.py` |
| [ExplainableML/ReNO](https://github.com/ExplainableML/ReNO) | MIT | 2025-09-15 (**bd6f6ac** — same revision the report audited) | Code only (uses public reward models) | `training/trainer.py`, `main.py`, `models/RewardStableDiffusion.py`, `models/utils.py` |
| [xie-lab-ml/Golden-Noise-for-Diffusion-Models](https://github.com/xie-lab-ml/Golden-Noise-for-Diffusion-Models) | Apache-2.0 | 2026-03-17 (f1ead26) | Inference + training code, data-collection script, prompt lists; weights for SDXL / DreamShaper / DiT on [HF](https://huggingface.co/Klayand/GoldenNoiseModel). **No SD-Turbo.** | `training/solver/SVD_NoiseSolver.py`, `inference/npnet_pipeline.py`, `training/noise_dataset.py`, `training/README.md` |
| [xiefan-guo/initno](https://github.com/xiefan-guo/initno) | Apache-2.0 | 2024-06-07 (fa021c4) | Per-sample optimization code (SD 1.4), no learned predictor | `initno/pipelines/pipeline_sd_initno.py` |
| [Karine-Huang/T2I-CompBench](https://github.com/Karine-Huang/T2I-CompBench) | MIT | 2026-09-04 (**4aa4042** — same head the report observed) | Eval code, prompt splits, GORS LoRA checkpoints | `BLIPvqa_eval/BLIP_vqa.py`, `BLIPvqa_eval/test.sh`, `Readme.md`, `examples/dataset/*` |
| [cvlab-kaist/NoiseRefine](https://github.com/cvlab-kaist/NoiseRefine) | — | 2026-01-31 (gh-pages only) | **No code**: repo says "code and weights will be available soon" | — (paper PDF read instead, [ICLR 2026](https://proceedings.iclr.cc/paper_files/paper/2026/file/985786d06c1e45e9e8c65f7aca3547e4-Paper-Conference.pdf)) |
| LeNO ([arXiv 2611.06255](https://arxiv.org/abs/2611.06255), exists, submitted 2026-11-04, Kim/Kim/Ye, KAIST) | — | — | **No code repo found.** A third-party summary also says none is released. | Paper text only (Eq. 5–7, 14–17) |
| Noise PPO ([arXiv 2506.12036](https://arxiv.org/abs/2506.12036)) | — | — | **No official repo found** (only listed in "awesome" lists) | Paper text only |

### (a)–(d): exactly how each one does it
**HyperNoise (SD-Turbo path, `create_sdturbo_functions` in `training/trainer.py`, `setup_model_with_lora` in `main.py`)**
- (a) Parametrization: the noise network **is the SD-Turbo UNet itself + LoRA (rank 128)**. It is called once as `unet(sample=latents, timestep=999.0, encoder_hidden_states=prompt_embeds)`, and the output is **added**: `latents = pred_latents + latents` (`enable_modulate_noise=True`). `patch_lora_layer` replaces `conv_out`'s forward with `scaled_base_lora_forward`, which returns **only the LoRA branch** (`lora_B(lora_A(x)) * scaling`). PEFT `init_lora_weights="gaussian"` gives B = 0 [standard PEFT behaviour, not re-checked in PEFT source], so **f(z) = 0 at init: an exact identity map**. Prompt conditioning is full token-level cross-attention through the pretrained UNet, not a pooled vector.
- (b) Gaussian shell: **no projection**. Instead the loss has `reg_type="l2"`: `torch.mean(torch.square(pred_latents))` × `reg_weight` (0.5 in `arguments.py` and the SD-Turbo script). This is the ½‖f‖² KL approximation from the paper. A "kl" option with the ReNO radial term also exists.
- (c) Training: **reward loss only, no stored pairs**. The generated image (`pipe.apply(..., num_inference_steps=1, guidance_scale=0.0)`) is scored by the reward models (HPS 5.0, ImageReward 1.0, CLIP 0.01, PickScore 0.05 by default), plus the L2 term. Fresh `torch.randn` latents are drawn every step (`latent_type="inf"`). The SD-Turbo script uses SGD with lr 1e-3, grad_clip 10, batch 18, 6 GPUs. `task="all"` = T2I-CompBench `*_train.txt` + ABC-6K + Pick-a-Pic prompts.
- (d) Evaluation in repo: reward metrics + image grids on example prompts. GenEval is run externally with 4 seeds (paper). There is no explicit noise-floor test in the code.

**ReNO (bd6f6ac)**
- Per-sample: `latents = torch.nn.Parameter(torch.randn(...))`, 50 iterations. Regularization = `0.01 * (0.5‖z‖² − (d−1) log‖z‖)` (the Gaussian-shell radial term). Grad clip on latents. **Best iterate is picked by total reward loss** (`total_reward_loss` before adding the regularizer), matching the report. The `t2i-compbench` task reads `../T2I-CompBench/examples/dataset/{prompt}.txt` (the full category file, e.g. `color.txt`, 859 lines), one fresh random latent per prompt.
- Decode: `1/0.18215 * latents`, VAE decode. The pipeline calls diffusers' `prepare_latents`.

**diffusers (verified in current `main` source)**
- `prepare_latents` **multiplies even user-supplied latents by `scheduler.init_noise_sigma`**. For `EulerDiscreteScheduler` with `timestep_spacing="trailing"` (SD-Turbo's config on HF, verified) this returns `max_sigma`, not 1.
- So a unit-norm z stored at one point and fed at another must go through the same `prepare_latents` call in every arm. Feeding pre-scaled or post-scaled z inconsistently is a classic silent bug (risk, not a finding about Ali).
- `do_classifier_free_guidance = guidance_scale > 1 and ...`, so guidance 0 and guidance 1 are **identical** (both no CFG). The report's §6 worry "guidance 0 vs upstream default 1" is moot for this pipeline.

**NPNet / Golden Noise (`SVD_NoiseSolver.py`, `npnet_pipeline.py`)**
- (a) Predicts the **full target noise**, not a residual: `golden = unet_svd(z) + (2·sigmoid(α)−1)·text_emb (+ β·unet_embedding(z + text_emb))`. α starts at 0 → text term gated off at init. The text embedding is an `AdaGroupNorm` over the flattened 77×2048 token embeddings.
- (b) No norm projection.
- (c) **Plain MSE to paired target noise** (`mse_loss(golden_noise, optimized_noise)`), AdamW lr 1e-4, 30 epochs. Targets are DDIM-inversion "re-denoise" noises, **filtered** (`--discard`, `--pick`) to keep only pairs whose image scored better.
- (d) Test generation in `main.py`; paper reports metric means. No noise-floor/CI code seen. Data scale is 100k / 80k / 600 pairs (paper).

**InitNO**: optimizes `mu`, `log_var` of an affine reparam `z' = z·exp(½ log_var) + mu`, then pushes KL(μ,σ ‖ N(0,1)) back below 0.001 each step. That keeps the optimized noise statistically Gaussian. Per-sample only.

**T2I-CompBench BLIP-VQA (`BLIP_vqa.py`)**: spaCy `noun_chunks` → one question per noun phrase (`np_num`, default 8) → per-image `reward_final *= reward[:, i]` (product) → `'{:.4f}'` → mean over images in `blip_vqa_score.txt`. The README protocol: **"10 images are generated per prompt … and we use the fixed seed across all methods."**

**NoiseRefine (paper, ICLR 2026, §3.2)**: they tried **directly regressing initial noise → inversion noise (10K pairs, one fixed prompt) and got "blurry reconstructions"**. "To sidestep this issue, we optimize the objective in the image space rather than directly in the noise space": L2 between images. Prop. 1 bounds noise distance by image distance.

**LeNO (paper)**: residual a = η·μθ(z,c) + σε, then **norm-preserving projection** `T(z,a) = ‖z‖·(z+a)/‖z+a‖` (Eq. 7). Trained by Local GRPO on scalar rewards with an L2 penalty on μθ (Eq. 17). Its results say GoldenNoise-style offline supervision gives "only marginal gains".

---
## 2. Ali's setup vs these recipes

| Design axis | Working recipes | Ali (report) | Effect |
|---|---|---|---|
| Training signal | Reward through the generator (HyperNoise, LeNO, Noise PPO) or image-space loss (NoiseRefine) | Latent MSE to stored z* (§3.2–3.4) | **Method.** NoiseRefine reports noise-space regression fails even on 10K single-prompt pairs. |
| Target predictability | Inversion targets (NPNet, NoiseRefine) are a smooth function of z | ReNO z*: within-prompt Δ cos ≈ 0.01, Δ ≈ 4% of variance, z* ≈ 0.98 cos to z0 (§5.5) | **Method.** The MSE-optimal Δ̂ ≈ 0, which matches the identity collapse. |
| Data | ≈70k prompts (HyperNoise); 100k pairs (NPNet) | 1,080 train / 180 val pairs (1,260), later 2,407 (§5.5) | **Method / scale.** |
| Mapper capacity / conditioning | Full pretrained UNet + LoRA, token cross-attention (HyperNoise); UNet + token-level AdaGroupNorm (NPNet) | Compact CNN + FiLM from one **pooled** vector e(p). §3 says the "text encoder and pooling rule are proposed but not yet connected or verified" | **Possible bug *or* design weakness.** If e(p) is constant or wrong, the mapper is prompt-blind. |
| Identity at init | Exact (zero LoRA B; NPNet gate α = 0) | Zero-init output in some runs (§5.5) | OK |
| Gaussian-shell control | L2 on f (HyperNoise), norm projection (LeNO), KL (InitNO) | None in mapper; radial term only in teacher (Eq. 1) | Minor, since Δ̂ is tiny (≈0.4–1.7% of rms z) **[derived, follow-up 1]** |
| Can it fit? | — | "FiLM M1 underfits even a single pair"; val→val memorization ≈ 0.041 (§5.5) while a bottleneck MLP drives train MSE to 0.0152 | **Strong bug signal for M1** (or an optimization fault): any working regressor overfits one pair. |
| Eval protocol | CompBench: fixed seeds shared across methods | Matched prompts/seeds claimed; 15 prompts × 12 seeds; no noise floor | Can't separate −0.0245 from noise. |

**Evidence for "method limitation":** identity floor 0.041623 with R² of identity 0.960, scale-law gap ~2–3×10⁻⁴ vs the ~1.16×10⁻² needed, bottleneck MLP memorizing train (+63.86%) but not val (−1.22%), CVAE best-of-8 still +0.23% (§5.5). Externally, NoiseRefine's failed noise-space regression and LeNO's "marginal gains" for offline supervision point the same way.

**Evidence for "possible bug":**
- M1 can't fit even one pair.
- §3 says text conditioning is "not yet connected or verified".
- M3 val MSE is 1587.7354.
- The MemSaveDropout replacement is applied in held-out generation (§6); whether the teacher/ReNO path used the same patch is not stated.
- The arms were generated in a "Dual-account" run (§5.5) with no per-arm provenance.
- "Below random" despite a ~1% latent change.

None of these is proven to be a bug; each needs Ali's code.

---
## 3. Decision protocol (run in order; each step is MPS- or single-T4-sized)
Use the 180 held-out (prompt, seed) pairs unless stated. "BUG" means the pipeline is broken; "METHOD" means it works but the approach doesn't.

1. **Zero-residual identity through the mapper path (MPS, ~180 one-step decodes).** Force Δ̂ = 0 inside the exact M1 inference code, generate, compare to the stored random images. Same dtype, device and decode: max |pixel diff| must be **0** (or, across devices, LPIPS ≈ 0 / PSNR > 40 dB, after first checking on-device repeatability). **Nonzero → BUG** (arm asymmetry: scaling, dtype, seed, prompt, dropout).
2. **Determinism and noise floor (MPS or T4).** Re-generate the random arm twice with the same seeds (must be identical), then once with *new* seeds. Score all with the same CompBench BLIP-VQA. Report Equal-cat with a prompt-cluster bootstrap 95% CI and a seed bootstrap. If |random − random-reseed| ≳ 0.025, **the "below random" claim is noise (neither BUG nor METHOD)**. If re-scoring the same images gives different numbers → **evaluator BUG**.
3. **Norm and scale check (CPU, seconds).** For every arm log mean ‖z‖/√d (should be ≈ 1 for unit-Gaussian z before `prepare_latents`), the mean/std of ẑ, and ‖Δ̂‖/‖Δ‖. ẑ at ≈ init_noise_sigma scale in one arm only, or ‖ẑ‖/√d far from 1 → **BUG**.
4. **Teacher reproduction (T4, 180 decodes).** Feed stored z* through the *same* held-out pipeline; BLIP-VQA must reproduce ≈ 0.7427 (within the step-2 CI) and pixels must match the stored teacher images. Mismatch → **BUG** in storage/generation of z* (or the teacher images were produced by a different path).
5. **Mapper fed z\* as input and Δ̂ = Δ oracle (CPU).** (i) Generate with ẑ = z + (z* − z) through the mapper code path → must equal step 4's images exactly. (ii) Run the mapper on z*; it should output Δ̂ ≈ 0 if trained toward a fixed point, but there is no guarantee — mainly a sanity check that inputs and outputs are not swapped/denormalized wrongly. A huge or NaN output → **BUG** in normalization (µ∆, s∆ inverse).
6. **Shuffled-prompt control (CPU/MPS).** Evaluate val MSE and Δ̂ with prompts shuffled across samples. **Identical metrics with shuffled prompts → the text path is dead (BUG)**, consistent with §3's "not yet connected or verified" warning.
7. **Overfit-one-batch (CPU/MPS, minutes).** Train M1/M2 on 1 pair, then 8, then 64, with lr sweep, no weight decay, no augmentation. Must reach MSE ≪ identity (e.g. < 1% of 0.0416) on those pairs. **Fails on 1 pair → BUG** (architecture/optimizer/normalization). Passes but val stays at identity → **METHOD** (unpredictable target), consistent with the MLP result.
8. **Image-space sanity on train pairs (MPS).** For the 8 overfit pairs, decode ẑ and compare BLIP-VQA vs teacher images. Matches teacher → the pipeline can carry a correct correction end-to-end; then any held-out failure is **METHOD/generalization**.
9. **Method-fix path: HyperNoise-style reward fine-tune (Kaggle T4 after 2026-12-05).**
   - Keep the residual form, zero-init the last layer, and replace MSE-to-z* with `reward_loss(G(z+f(z,p))) + 0.5·mean(f²)`.
   - Use a single reward (ImageReward) or two, CompBench `*_train.txt` prompts, and fresh `randn` z each step. That is the HyperNoise recipe.
   - Evaluate on the same 180 held-out pairs with step-2 CIs.
   - Beats the step-2 random CI → **the old failure was METHOD**. Still ≤ random while steps 1–8 passed → the problem is capacity/data/compute scale (HyperNoise used the full UNet+LoRA and ≈70k prompts on 6 GPUs).
   - Optional: add LeNO's norm projection `‖z‖·(z+f)/‖z+f‖`.

**Runnable reference code (README commands, not run here):**
- ReNO on SD-Turbo, CompBench generation (verified README): `python main.py --task "t2i-compbench" --prompt "color" --model "sd-turbo"` (repeat for `shape`, `texture`), with T2I-CompBench cloned beside ReNO. Score with `bash BLIPvqa_eval/test.sh` from the CompBench repo (images in `examples/samples/`).
- HyperNoise SD-Turbo training: `scripts/sd-turbo_hypernoise.sh`, which is `torchrun --nproc_per_node=6 main.py --task all --model sd-turbo --train_type noise --lora_rank 128 --optim sgd --lr 1e-3 --batch_size 18 --reg_weight 0.5 --last_layer_name conv_out --latent_type inf ...` with CompBench cloned in the parent dir. **Too heavy for a T4 as-is.** `--use_checkpoint`, `--memsave`, smaller `--lora_rank`/`--batch_size`, and fewer rewards are available flags, but whether it fits in 16 GB is **[unverified]**. No SD-Turbo HyperNoise weights are released.
- NPNet: inference via `inference/npnet_pipeline.py` with HF weights, SDXL/DreamShaper/DiT only. Not usable on SD-Turbo without retraining.

---
## 4. Bottom line (honest confidence)
- **The "no gain" result is mostly METHOD (≈75% confidence).** Supervised latent-MSE on ~1k ReNO pairs is predicted to collapse to identity by Ali's own diagnostics (unpredictable seed-specific Δ, R² 0.960, scale law, MLP memorization). The two closest published cases agree: NoiseRefine's failed noise-space regression, and LeNO calling offline supervision marginal. Every learned predictor that clearly beat random trained on rewards or image-space loss, at far larger data/capacity.
- **The "worse than random" part is most likely noise or an arm-asymmetry bug, not a real harm (≈60% noise, ≈25% bug, ≈15% real).** The mapper moves z by only ~1%. Steps 1–2 settle this in under a GPU-hour.
- **There is a separate, real bug signal in the M1 implementation.** FiLM M1 cannot overfit a single pair, and the text-conditioning path is self-described as unverified. Steps 6–7 settle that on CPU.
- **Only his code can settle:** whether all four arms share one generation path and scaling; whether e(p) is live; whether z* round-trips to 0.7427; and whether M1 can overfit. Fixing those will not by itself make supervised MSE work. The literature-backed path forward is step 9.
