# Section 8 — expanded literature and runnable implementations

Checked 2026-11-22. This note expands `research/notes/section8_parallel_implementations_seed.md` and the paper list in `notebooks/research_complete/06_section8_literature_research.ipynb`. The seed table is unchanged. Machine-readable records, including the seed rows, are in `artifacts/pipeline_notebook_run/section8_implementations.json`.

No experiment in this file was run. Author-reported scores are not copied here. A link is listed only after a live page, GitHub API record, raw file, or Hugging Face config was fetched on 2026-11-22, or it is already pinned in `research/literature/`. Papers with no located repository have `code_url: null`.

## Path ids

These ids union the seed list and the Section 8 notebook.

| id | Meaning in this project |
|----|-------------------------|
| 0 | Shared teacher, generator, rewards, and evaluation |
| 1 | Token routing and generator-side attention binding |
| 2 | Frequency-aware latent refinement |
| 3 | Latent mapping, CVAE, and amortized noise models |
| 4 | Initial-noise optimization and latent-geometry constraints |
| 5 | Sampling, few-step generators, and stochastic mappers |

The report sections in `reports/path-1.tex` through `reports/path-5.tex` use a different five-way split (semantic routing, multiscale frequency, adaptive refinement, trust region, mixture). Paths 1 and 2 match. Report path 3 is the shared-residual refiner in `src/path3_refinement.py`. Report paths 4 and 5 are geometry and mixture code, which this catalog files under ids 4 and 5 together with the notebook's InitNO/ReNO and sampling papers.

## Checked generator shapes

Fetched from Hugging Face configs on 2026-11-22:

| Checkpoint | Text width | UNet latent |
|------------|------------|-------------|
| `stabilityai/sd-turbo` | CLIP text hidden size **1024**, UNet `cross_attention_dim` **1024** | `in_channels` 4, `sample_size` 64 |
| `runwayml/stable-diffusion-v1-5` | CLIP text hidden size **768** | 4 × 64 at 512 px (standard SD 1.x VAE) |
| `stabilityai/stable-diffusion-xl-base-1.0` | text encoders hidden size 768 and 1280 | `in_channels` 4, `sample_size` **128**, `cross_attention_dim` **2048** |

`configs/path1_semantic_routing.json`, `configs/path2_sweep.json`, `configs/path3_sweep.json`, and `configs/path4_geometry.json` set `text_dim` 768. That width matches SD 1.5. It does not match the SD-Turbo text encoder that the assignment freezes. A mapper trained at 768 cannot be pointed at SD-Turbo prompt states without a projection or a config change. SDXL latents are 128×128 at 1024 px, so SDXL noise-mapper code is also a different tensor layout.

The SD-Turbo model card describes a distilled SD 2.1 generator for 1–4 steps and shows an example with `guidance_scale` 0. Weight use is under the Stability AI license linked from that card. Code licenses below are separate.

## 0 — Teacher, rewards, and evaluation

| Work | Year | Paper | Code | License | Where it runs |
|------|------|-------|------|---------|----------------|
| ReNO | 2024 | https://arxiv.org/abs/2406.04312 | https://github.com/ExplainableML/ReNO | MIT | README models: `sd-turbo`, `sdxl-turbo`, `pixart`, `hyper-sd`. `environment.yml` pins `diffusers==0.30.0`. This is the teacher. |
| Noise Hypernetworks | 2025 | https://arxiv.org/abs/2508.09968 | https://github.com/ExplainableML/HyperNoise | MIT | `main.py` branches on `sd-turbo`, SANA, and FLUX. Reward-tilted LoRA on the UNet, not paired residual MSE. |
| Adversarial Diffusion Distillation | 2023 | https://arxiv.org/abs/2311.17042 | https://github.com/Stability-AI/generative-models | MIT code | Origin of SD-Turbo. Weights stay under the Stability license. |
| ImageReward | 2023 | https://arxiv.org/abs/2304.05977 | https://github.com/zai-org/ImageReward | Apache-2.0 | `THUDM/ImageReward` resolved to `zai-org/ImageReward` on 2026-11-22. ReNO/HyperNoise reward. |
| HPSv2 | 2023 | https://arxiv.org/abs/2306.09341 | https://github.com/tgxs002/HPSv2 | Apache-2.0 | ReNO README: OpenCLIP tokenizer may need a manual download. |
| PickScore / Pick-a-Pic | 2023 | https://arxiv.org/abs/2305.01569 | https://github.com/yuvalkirstain/PickScore | MIT | ReNO reward and Golden Noise's optional filter. |
| T2I-CompBench | 2023 | https://arxiv.org/abs/2307.06350 | https://github.com/Karine-Huang/T2I-CompBench | MIT | Official Disentangled BLIP-VQA. Image-level, so the generator can be SD-Turbo, SD 1.5, or SDXL. Pin the commit. v1 and ++ are different papers under one arXiv id. |
| BLIP | 2022 | https://arxiv.org/abs/2201.12086 | https://github.com/salesforce/BLIP | BSD-3-Clause, archived | Reference implementation. Score with the T2I-CompBench script so the question template stays the official one. |
| TIFA | 2023 | https://arxiv.org/abs/2303.11897 | https://github.com/Yushi-Hu/tifa | Apache-2.0 | Extra VQA faithfulness diagnostic. |
| GenEval | 2023 | https://arxiv.org/abs/2310.11513 | https://github.com/djghosh13/geneval | MIT | Detector-based object, count, color, and position. ReNO can emit its prompts. Secondary to BLIP-VQA here. |
| FID | 2017 | https://arxiv.org/abs/1706.08500 | https://github.com/mseitzer/pytorch-fid | Apache-2.0 | Folder-to-folder Inception distance for any generator. |
| clean-fid | — | repo is the checked source | https://github.com/GaParmar/clean-fid | MIT | Alternate FID with explicit resize. Pick one implementation and keep it fixed. |

HyperNoise correction: the seed row cited arXiv:2407.16807 and left the code as TBD. The live arXiv record for this paper is 2508.09968, and the training repo above is the official one. Do not use 2407.16807 as this paper.

## 1 — Token routing

Path 1 in `src/path1_routing.py` is masked cross-attention from spatial mapper features onto frozen text tokens. Two literatures share the words "token routing" and should stay separate.

**Generator cross-attention and attribute binding.** These intervene on Stable Diffusion during sampling. They are baselines and diagnostics for whether a prompt's subject tokens are attended, which is the comparison drawn in `reports/path-1.tex`.

| Work | Year | Paper | Code | License | Checked targets |
|------|------|-------|------|---------|-----------------|
| Attend-and-Excite | 2023 | https://arxiv.org/abs/2301.13826 | https://github.com/yuval-alaluf/Attend-and-Excite | MIT | SD 1.4 by default; `--sd_2_1 True` for SD 2.1. The seed URL `AttendAndExcite/Attend-and-Excite` resolved to this repo. Diffusers also has `StableDiffusionAttendAndExcitePipeline`; current main docs mark it deprecated. Examples use guidance 7.5 and 50 steps. |
| SynGen | 2023 | https://arxiv.org/abs/2306.08877 | https://github.com/RoyiRa/Linguistic-Binding-in-Diffusion-Models | no license detected | README downloads `CompVis/stable-diffusion-v1-4`. spaCy dependency parse, then inference-time attention overlap. |
| Structured Diffusion | 2023 | https://arxiv.org/abs/2212.05032 | https://github.com/weixi-feng/Structured-Diffusion-Guidance | MIT in `LICENSE` (GitHub SPDX field was `NOASSERTION`) | README demo is SD 1.4, PLMS, constituency or scene-graph parser. |
| Divide-and-Bind | 2023 | https://arxiv.org/abs/2307.10864 | https://github.com/boschresearch/Divide-and-Bind | AGPL-3.0, archived | README: SD 1.5, Diffusers 0.21.4 update. Attendance and binding losses. AGPL is a real constraint on reuse. |
| InitNO | 2024 | https://arxiv.org/abs/2404.04650 | https://github.com/xiefan-guo/initno | Apache-2.0 | SD 1.4 / named SD 1.5. Cross-attention response and self-attention conflict scores. See path 4 as well. |

**Compute routing inside a DiT.** These drop or skip image tokens to save training FLOPs. They do not read a text-token sequence the way path 1 does.

| Work | Year | Paper | Code | License | Checked targets |
|------|------|-------|------|---------|-----------------|
| TREAD | 2025 | https://arxiv.org/abs/2501.04765 | https://github.com/CompVis/tread | CC BY-NC-SA 4.0 (`LICENSE.txt`) | `train.py` plus `routing_module.py`. Precomputed latents, DiT/EDM, ImageNet-style training. Non-commercial and share-alike. |
| MoDDiT | 2026 | https://arxiv.org/abs/2610.28086 | none found | — | Abstract checked. Routes DiT MLP and self-attention. No official repository located on 2026-11-22. |

## 2 — Frequency-aware latent refinement

`src/path2_experiment.py` splits a latent with a radial FFT (`bands`) and mixes coarse and full-resolution CNN heads. The external codes below are the closest runnable pieces.

| Work | Year | Paper | Code | License | Checked targets |
|------|------|-------|------|---------|-----------------|
| FreSca | 2025 | https://arxiv.org/abs/2504.02154 | https://github.com/WikiChao/FreSca | MIT | `core/fresca.py` `Fourier_filter` was fetched. Paper scales the CFG noise difference and discusses SDXL and SD3. SD-Turbo's card example uses guidance 0, so that difference is absent in the one-step assignment setting. The function still applies to a 4×64 residual. |
| FreeU | 2024 | https://arxiv.org/abs/2309.11497 | https://github.com/ChenyangSi/FreeU | MIT | README scales for SD 1.4, 1.5, 2.1, and SDXL. Diffusers `enable_freeu` attaches to UNet pipelines. SD-Turbo's UNet config is compatible with the hook. Published scales are for those base models. FreeU rescales UNet skip and backbone features; path 2 rescales the mapper residual in Fourier space. |
| FlexiEdit | 2024 | https://arxiv.org/abs/2407.17850 | https://github.com/kookie12/FlexiEdit | Apache-2.0 | README: SD v1-4, v1-5, and v2-1, and about 20 GB. Masked DDIM-latent frequency edit for non-rigid editing. |

## 3 — Latent mapping and CVAE

The assignment's M2 is a conditional distribution over the ReNO correction. The runnable matches are partial.

| Work | Year | Paper | Code | License | What can actually be trained |
|------|------|-------|------|---------|-------------------------------|
| Noise Hypernetworks | 2025 | https://arxiv.org/abs/2508.09968 | https://github.com/ExplainableML/HyperNoise | MIT | End-to-end SD-Turbo noise module with the same reward family as ReNO. Objective is reward tilting, not imitation of a stored ReNO latent. |
| Golden Noise (NPNet) | 2025 | https://arxiv.org/abs/2411.09502 | https://github.com/xie-lab-ml/Golden-Noise-for-Diffusion-Models | Apache-2.0 | `training/dataset_collection.py` builds source/target noise `.npz` pairs; `training/main.py` trains the mapper. `--pipeline` values in the README: `SDXL`, `SD2.1`, `DS-turbo`, `DiT`. The paper's turbo model is DreamShaper-xl-v2-turbo, not `stabilityai/sd-turbo`. SD 2.1 matches SD-Turbo's 4×64 / 1024-d layout and still uses different weights and a multi-step scheduler. Some training files are linked from Google Drive, not stored in git. |
| PyTorch-VAE `ConditionalVAE` | — | repo | https://github.com/AntixK/PyTorch-VAE/blob/master/models/cvae.py | Apache-2.0 | Class-conditional image CVAE (`num_classes`, default `img_size` 64). Useful ELBO scaffold. The conditioner is not text, and the target is not a 4-channel residual. |
| VQ-Diffusion | 2022 | https://arxiv.org/abs/2111.14822 | https://github.com/microsoft/VQ-Diffusion | MIT | Discrete VQ tokens and a separate VQ-VAE. Cited by the Section 8 notebook. It does not consume SD latents. |
| LABridge | 2025 | [NeurIPS PDF](https://proceedings.neurips.cc/paper_files/paper/2025/file/4a17cd29ced0443bcff689fbb0d32d5e-Paper-Conference.pdf) | none found | — | Shao, Xia, Ren, Wang, Xiao. Text-to-latent-mean encoder and a mean-conditioned OU process. No public code found on 2026-11-22. |
| Kaleido Diffusion | 2024 | https://arxiv.org/abs/2405.21048 | none found | — | Autoregressive discrete latents as extra conditions. `zai-org/Kaleido` is a different video model. |
| Sohn, Lee, and Yan, conditional VAE | 2015 | already in `research/literature/papers/` | no official PyTorch release | — | The M2 citation. Train with the local mapper or the PyTorch-VAE scaffold above. |

Noise Diffusion (CVPR 2025, https://arxiv.org/abs/2411.16503, https://github.com/Bomingmiao/NoiseDiffusion, MIT) optimizes the initial latent with an LVLM score and a Gaussian noise step. README demos are `run_sd.py` and `run_sd3.py` and state a 48 GB GPU. It is training-free and has no checked SD-Turbo script.

## 4 — InitNO, ReNO, and noise optimization

| Role | Repo | Fit to this assignment |
|------|------|------------------------|
| Teacher that writes \(z^\*\) | ExplainableML/ReNO | Direct. `--model sd-turbo`. Needs ImageReward, HPSv2, and PickScore if the four-reward teacher is used. CLIP is the fourth term; the local audit records a CLI weight mismatch with the paper. |
| Learned stand-in for test-time noise opt | ExplainableML/HyperNoise | Direct SD-Turbo training script. Compare objectives explicitly: reward tilting versus paired imitation. |
| Paired noise regression, other generators | Golden-Noise-for-Diffusion-Models | Closest open training loop that supervises a small network on \((x_T, x'_T, c)\). Retarget the pipeline before calling it an SD-Turbo run. |
| Attention-scored noise opt | xiefan-guo/initno | SD 1.x diagnostic for path 1. The scores can be logged on SD 1.5 generations. Porting the attention hooks to SD-Turbo's one-step UNet is new work, not a flag in that repo. |
| LVLM noise opt | Bomingmiao/NoiseDiffusion | Heavier than InitNO. README memory note is 48 GB. |

`src/path4_geometry.py` and `configs/path4_geometry.json` add a radial penalty and an \(\ell_2\) ball on the correction. That is local code. Conn, Gould, and Toint remain the report citation and have no implementation repo in this catalog.

## 5 — Sampling

| Work | Year | Paper | Code | License | Use |
|------|------|-------|------|---------|-----|
| Diffusers | — | https://github.com/huggingface/diffusers | same | Apache-2.0 | Load `stabilityai/sd-turbo` with the card's 1–4 step, guidance-0 setting. Schedulers, FreeU, and training examples live here. SD 1.5 and SDXL pipelines are the same library with the shapes in the table above. |
| DDIM | 2021 | https://arxiv.org/abs/2010.02502 | https://github.com/ermongroup/ddim | MIT | Pixel-space reference implementation. For latent SD sampling, use `DDIMScheduler` in diffusers. A 50-step DDIM trajectory is a different generator from one-step SD-Turbo. |
| DPM-Solver / DPM-Solver++ | 2022 | https://arxiv.org/abs/2206.00927 and https://arxiv.org/abs/2211.01095 | https://github.com/LuChengTHU/dpm-solver | MIT | Multi-step ODE solvers. Diffusers has `DPMSolverMultistepScheduler` for SD 1.5 and SDXL. Replacing SD-Turbo's 1-step schedule with these solvers changes the teacher’s generator. |
| Latent Consistency Models | 2023 | https://arxiv.org/abs/2310.04378 | https://github.com/luosiallen/latent-consistency-model | MIT | Few-step distillation for SD-family UNets. Different checkpoint family from SD-Turbo. |
| ADD | 2023 | https://arxiv.org/abs/2311.17042 | Stability-AI/generative-models | MIT code | The distillation method SD-Turbo actually uses. |

`configs/path5_sweep.json` compares a mixture head with M2 and M3 and sets `sample_steps` on the diffusion mapper. Those steps denoise the correction, not the image. Image-generator step count stays the frozen SD-Turbo setting.

## Experiment hooks that can be started from these repos

1. **Teacher pairs.** `ExplainableML/ReNO` with `--model sd-turbo`, rewards pinned, and the best-of-trajectory latent saved. That is the training target for every mapper.
2. **Amortized control.** `ExplainableML/HyperNoise --model sd-turbo` on the same prompts. Report it as reward-tilted LoRA, in parallel with paired M1/M2/M3, and keep the compute budget visible.
3. **Paired-noise training pattern.** Golden Noise's `dataset_collection.py` / `main.py` is the closest open supervised noise-mapper loop. An SD-Turbo run needs a pipeline adapter; the published `DS-turbo` flag is DreamShaper-xl turbo.
4. **Path 2 smoke.** Call FreSca `Fourier_filter` on the mapper residual \(\Delta\), which is already the seed plan. Do this on the 4×64 tensor. Skip CFG-difference scaling for the guidance-0 SD-Turbo generator.
5. **Path 1 diagnostic.** InitNO or Attend-and-Excite attention maps on SD 1.5, as a generator-side binding baseline. The mapper's own cross-attention is a separate module in `src/path1_routing.py`.
6. **M2 plumbing.** `ConditionalVAE` in PyTorch-VAE for a finite ELBO on synthetic tensors, then the project's text-conditioned M2 for real pairs.
7. **Score.** T2I-CompBench BLIP-VQA on color, shape, and texture, one category per official prompt file. TIFA and GenEval can be logged beside it and labeled secondary.
8. **FID.** `pytorch-fid` or `clean-fid`, one choice, one reference set, one resize. Small test splits stay exploratory.

Reward weights and the ReNO CLI-versus-paper CLIP weight are already audited in `research/literature/primary-source-audit.md`. This note does not change that audit.

## Left without code on purpose

- MoDDiT (https://arxiv.org/abs/2610.28086): paper only.
- LABridge: proceedings PDF only.
- Kaleido Diffusion (https://arxiv.org/abs/2405.21048): paper only. The unrelated `zai-org/Kaleido` video repo is excluded.
- Sohn et al. 2015 CVAE: PDF already in the repo; no official training code.

## Verification

GitHub license fields were read from the REST API on 2026-11-22, with two file-level checks where the API was ambiguous: TREAD `LICENSE.txt` (CC BY-NC-SA 4.0) and Structured Diffusion `LICENSE` (MIT). arXiv titles were read from the abstract pages for every arXiv URL in the JSON except papers already stored under `research/literature/papers/` (ReNO, DDIM, FID, GenEval, Pick-a-Pic). FreSca `core/fresca.py` and PyTorch-VAE `models/cvae.py` were fetched. SD-Turbo, SD 1.5, and SDXL config JSON were fetched from Hugging Face.
