# Code audit: Ali's held-out M1/M2 vs random (2026-12-03)

Source: read-only copy of Ali's tree (src, configs, tests, README, selected artifacts, 180 test records, selected `best.pt`, and the `.npy` files from `heldout-images.zip`). I only wrote to temporary folders on his Mac, and deleted them after copying. Numbers marked [derived] are my own CPU computations from his artifacts. Scripts are in `/workspace/ali-diag/`.

## Verdict
* **No arm-asymmetry bug was found.** All arms (random, teacher, M1, M2) go through one code path, and the teacher-generation renderer uses the same one. The only per-arm difference is the latent tensor.
* **"No gain" comes from the method and data.** The mappers learned the conditional mean: a prompt-agnostic shared pattern plus a radial shrink. They did not learn the pair-specific ReNO direction.
* **"Worse than random" is statistically real on this test set, but it is one draw.** It is −0.025 Equal-cat, and the CI excludes 0 under both bootstraps. M1 and M2 apply nearly the same perturbation (cos 0.83), so they are not two independent failures. The test set has only 15 prompts (5 per category). Steps 1, 2 and 6 decide between "the shared learned direction hurts texture" and "small-sample perturbation noise."

## Q1. Same code path across arms? Yes
* `heldout_images.py:436-447`: random=`z`, teacher=`target`, M1/M2=`map_individually(...)`, then `input_latent = mapped.to(device, float16)` with the comment "never pre-scale".
* `:458-461`: every arm uses `Generator(device).manual_seed(2718)` and `pipe.apply(latents=…, prompt=row['text'], num_inference_steps=1, guidance_scale=0.0, 512×512)`.
* `:474-476`: identical clamp, uint8 and PNG handling.
* The teacher renderer `real_teacher_dataset.py:530-537` is byte-for-byte the same convention.
* `init_noise_sigma` = 14.6146 and is applied once inside upstream `prepare_latents`, the same way for every arm.
* z convention is checked in `:194-196` (CPU randn fp32 → fp16). The runtime pooled embedding must equal the record (`:555-561`), so the report's §3 caveat "not yet connected/verified" is outdated.
* [derived] For all 180 pairs, `random-output.npy` == `initial.npy` and `teacher-output.npy` == `teacher.npy`.
* [derived] A CPU rerun of his `load_mapper` + `map_individually` reproduces the stored Kaggle M1 outputs: max abs diff 2e-3, median 1.5e-5 (fp16 rounding).

## Q2. Inputs and conditioning
* The text input is the CLIP `pooler_output` (EOS token, max_length padding), 1024-d, norm ≈34 (`real_teacher_dataset.py:471-486`). It is the same at training and inference.
* FiLM is **not dead**. FiLM weight norms are ≈4.8 (M1). [derived] A within-category prompt derangement changes M1's correction by 61% (cos 0.81); zero text changes it by 69%.
* The problem is the size of the whole correction: ‖ẑ−z‖/‖z‖ = 1.5% for M1 (1.4% for M2), against 20% for the teacher.
* `zero_init_output` defaults to False and is unset in the selected trials. Weight decay is 0. There is no clamp for M1 or M2.

## Q3. Training
* `production_mappers.py:239`: the loss is MSE on (z*−z−mean)/std. The normalisation is a scalar fitted on train data (`mapper_training.py:132-134`; mean −0.00085, std 0.2038). This is fine.
* Split: 90/15/15 prompts × 12 seeds, prompt- and group-disjoint (manifest; [derived] test∩train groups = 0). That gives only 1,080 training pairs.
* `metrics.json`: both M1 and M2 were selected at **epoch 2**. Validation MSE then rises (M1 0.04139 → 0.04315), and train normalised loss only falls to 0.93. This is overfitting with no learnable signal.
* M3 diverges (val MSE 1588).
* Minor mismatch: validation selection uses `prior_mean=True` (`mapper_training.py:177`), but the test arm samples u (`heldout_images.py:444`). [derived] The effect is negligible (cos 1.000, 1.6%).

## Q4. Evaluation
* Arms are staged identically (`heldout_images.py:505-519`, `t2i_blip_vqa_adapter.py:150-180`).
* Upstream `BLIP_vqa.py:20` uses `os.listdir` order. The adapter fails closed unless each question_id's image path matches the manifest (`adapter:264`).
* [derived] In all 720 rows, every question phrase appears in its own prompt, so the rows are not misaligned.

## Q5. Diagnostics [derived]
**Latents** (`latent_stats.py`, `radial_vs_score.py`, `probe_mappers.py`):
* Norms: ‖z‖ = 127.94, ‖M1‖ = 127.38, ‖M2‖ = 127.37, ‖teacher‖ = 130.06.
* Radial component (correction projected onto z): M1 −0.58 on **100%** of pairs (cos with z −0.30). Teacher −0.47 on average, but negative on only 66% of pairs, with sd 1.08 across pairs.
* Shared direction: M1 corrections share a common direction across pairs (mean pairwise cos 0.18; the mean pattern is 17.5% of correction energy). The teacher's corrections do not (0.001).
* Agreement: cos(M1 corr, M2 corr) = 0.83. cos(M1 corr, teacher corr) = 0.049, matching the report.
* Held-out MSE: identity 0.040773, M1 0.040708, and "identity + mean correction only" 0.040733. The constant pattern alone gives about 60% of M1's gain.

**BLIP** (Ali's own `paired_bootstrap`, groups within category, 10k resamples):

| Comparison | Diff | 95% CI |
|---|---|---|
| M1 − random | −0.0245 | [−0.0364, −0.0117] |
| M2 − random | −0.0254 | [−0.0390, −0.0112] |
| teacher − random | +0.129 | [+0.077, +0.184] |
| M2 − M1 | −0.0009 | [−0.0067, +0.0045] |

Recovery: M1 −19% [−31, −10]; M2 −20%.

My two-level bootstrap (prompts, then seeds):

| Comparison | Diff | 95% CI |
|---|---|---|
| M1 − random, Equal-cat | −0.0245 | [−0.048, −0.002] |
| M1 − random, texture | −0.064 | [−0.114, −0.020] |
| M1 − random, color | n/a | spans 0 |
| M1 − random, shape | n/a | spans 0 |

* The texture drop is negative for **5 of 5** texture prompts, for both M1 and M2. Per-prompt M1 drops: "rubber ball / fabric curtain" −0.096, "fabric dress / fluffy towel" −0.086, "rubber mat / metallic bracelet" −0.075.
* Per-image sensitivity is large: on texture, the mean |M1−random| per image is 0.11, from a 1.5% latent nudge.
* The radial shift is not what drives the scores: its correlation with per-image Δscore is about 0.
* Caveat: 5 groups per category makes both CIs optimistic.

## Ranked suspicious items (none is an arm bug)
1. Plain-MSE regression on 90 prompts (`production_mappers.py:239-242`, `mapper_training.py:132-135`). This makes the mapper collapse to the mean: a shared pattern plus shrink (**method**).
2. Checkpoint selection at epoch 2 by latent MSE (`metrics.json`; `heldout_images.py:98`). The selected models are essentially "initialisation + mean."
3. M1 and M2 share the same perturbation, so "both mappers below random" counts as one piece of evidence, not two.
4. n = 15 test prompts (5 per category).
5. `prior_mean` mismatch between selection and test (negligible).
6. Reliance on `BLIP_vqa.py:20` listdir order (guarded at `adapter:264`).

## Scripts (`/workspace/ali-diag/`; GPU scripts not executed)
* `diag_common.py`: reuses `H.load_selected`, `test_records`, `load_pipeline`, `map_individually`, the exact render block, `stage_vqa`, and the BLIP subprocess with `read_run`. The CLI takes the same arguments as `src.heldout_images`.
* `step1_zero_delta_identity.py`: renders random vs `strength=0` (must be pixel-identical), plus M1 strengths 0.25, 0.5, 1 and 2. `--prior-dir` checks the v9 PNGs and npy files.
* `step2_noise_floor.py`: reseedA/reseedB for the noise floor. `iso` is a random direction with the same norm as the M1 correction. `meanshift` adds only the shared M1 pattern. Also renders `m1`.
* `step6_shuffled_prompt.py`: renders m1, m1shuf, m1zero, m2 and m2shuf, using his `token_routing.shuffled_prompt_ids` derangement. Images always use the true prompt.
* `analyze_arms.py`: any baseline vs arms, using his `paired_bootstrap`.
* CPU tools already run (outputs are `*_out.txt`): `bootstrap_vqa.py`, `his_paired_bootstrap.py`, `latent_stats.py`, `radial_vs_score.py`, `probe_mappers.py`.
