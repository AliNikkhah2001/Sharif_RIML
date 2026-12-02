# reno-short-multireward-gate-v1

Phase A binding screen for the 15 vqav9 validation prompts. One seed each by default. Optional env **`RIML_GATE_MULTISEED_K=4`**: after the baseline 15, runs (K−1) extra joint seeds for `REQUIRED_NOUN_IDS` (bird / tin / volcano) and writes `multiseed_candidates.json` + `ms_*` PNGs for post-download noun-min/BLIP pick (~+0.24 GPU-h at K=4). Joint ReNO, **50 points** (49 SGD steps, lr 5, momentum 0.9, Nesterov, grad clip 0.1, guidance 0, one step, 512). Rewards: HPS 5, ImageReward 1, CLIP 1, PickScore 0.05. Saved frame is the joint weighted-loss argmin. ImageReward alone is logged and is not the saved latent.

This is not Equal-cat BLIP-VQA. Random is still **0.6135**. Teacher is **0.7427**. Fifteen images cannot be that mean. `clears_random_0_6135` stays false until a later 12-seed official score says otherwise.

`alinikkhah2001/reno-short-tto-priority-v1` is a different kernel (ImageReward-only Adam). Do not push that one as this screen. The v2+v3 union amortize is a control, not this path.

## What a CUDA run writes

Under `/kaggle/working/short_reno_gate/`:

| File | Contents |
| --- | --- |
| `plan.json` | Prompts, seed list, weights, pass rule. Written before any download. |
| `images/NN_identity.png` | Seed image at point 0. |
| `images/NN_best.png` | Argmin of `HPS*5 + ImageReward*1 + CLIP*1 + PickScore*0.05`. ImageReward alone is logged and is not this frame. Not a binding verdict. |
| `images/NN_latents.pt` | `z0`, `z_best`, `z_final` after the prompt finishes. |
| `images/NN_latents.partial.pt` | Rewritten after every scored point. Removed when the prompt finishes. |
| `scores_schema.json` | Field contract for `scores.json`. Not a measurement. |
| `selection_check.json` | CPU manufactured tensors. Joint best index must differ from the ImageReward-only index. Not an image and not a BLIP score. |
| `post_hoc_critique.json` | Free-LLM failure labels as Read metadata when the labels file is on disk. `replaces_gate_prompts` stays false. Absent on Kaggle, which does not change the 15 prompts. |
| `scores.json` | Schema `short-reno-gate-scores-v2`. Per-point HPS, ImageReward, CLIP, PickScore, weighted loss, and `component_deltas` (best minus identity). `noun_gate.visual_pass` stays null. |
| `summary.json` | `cuda_complete`, `cuda_partial`, `cuda_failed`, or `load_failed`. |
| `failures.json` | Present only when a prompt or the loader failed. |

`phase_a_passed` is always `null` in those files. A loss drop is not a pass.

## Failure handling

- Loader, clone, or dependency errors write `summary.json` with `status=load_failed` and exit non-zero. No scores are invented.
- A prompt exception is recorded in `failures.json` and the loop continues.
- CUDA out-of-memory or the 9-hour wall clock stops the remaining prompts, keeps the finished PNGs, and exits non-zero (`cuda_partial` or `cuda_failed`).
- HPS `torch.load` is forced to `weights_only=True`. There is no pickle fallback.
- PickScore is loaded as `CLIPModel` (the pinned config). Upstream `AutoModel` walks the timm registry and is not used.

A non-zero exit still leaves partial artifacts. Download them before judging the run empty.

## Why 50 points

The previous draft used 10 points (indices 0–9). The teacher that actually bound a noun used 50.

`artifacts/gate_teacher_upper_bound_2026-12-01/color_val_281__4893686914086676541.png` is the landed joint Tesla T4 teacher for `color_val:281` (seed `4893686914086676541`). The Read in `read_notes.json` shows yellow traffic-signal housings on a snow street. That trajectory has 50 points and 49 updates. The saved frame is **best index 43**. A 10-point screen never scores that index. The local 8-step ImageReward pair of the same prompt (`artifacts/short_tto_mps_v3/images/01_identity.png` and `01_best.png`) produced yellow lanterns, not signal housings.

The other four landed gate-prompt teachers select late frames too: best indices **46**, **48**, **49**, and **48**. Optimizer, weights, clip, and guidance already matched that teacher (SGD lr 5, momentum 0.9, Nesterov, grad clip 0.1, HPS 5 / ImageReward 1 / CLIP 1 / PickScore 0.05, guidance 0, one step, 512). The step count was the mismatch.

GPU time, from **1667** warm joint `timing.json` files under `artifacts/kaggle_teacher_downloads` (optimization only; model load excluded): median **72.13 s**, p90 **74.28 s**, max **80.29 s**. Fifteen prompts are **0.301 h** at the median, **0.310 h** at p90, and **0.335 h** at the max. The session wall stays **9 hours**.

The 180-image follow-on, only after the noun gate, uses the same 50-point recipe: **3.61 h** at the median and **4.02 h** at the max, still inside one 9-hour session before model load.

## Dec 5 runbook

Run from the repo root. One preflight print, then the push order, then the noun gate, then BLIP. Stop at the first failed step. Do not push while GPU remaining is **0.00h**. TPU hours are not a substitute. Do not start a second local SD-Turbo while `short_tto_mps_v3` holds MPS. Do not push `alinikkhah2001/reno-short-tto-priority-v1`.

Acceptance checklist (IR-only wins rejected, noun Read required): `artifacts/gate_dec5_acceptance_checklist.md`.

Optional local **noun-min CLIP Best-of-N** screen for the three required nouns (does not replace joint ReNO or Equal-cat BLIP): `src/noun_min_bon_select.py` — see checklist § “noun-min CLIP Best-of-N”.

Preflight, read-only, does not push and does not load a model:

```bash
.venv-tto/bin/python src/riml_goal_status.py
```

Last good poll before this runbook was tightened: primary GPU **0.00h** of 30.00h, refresh `2026-12-05T00:00:00`. Re-auth only when that status print says authentication is required. The 2026-12-01 repair used the refresh token in `~/.kaggle/credentials.json` via `session_manager.refresh_primary`.

### Push order

Confirm `notebooks/kaggle_short_reno_gate/kernel-metadata.json` before step 1: `enable_gpu` true, `enable_tpu` false, `enable_internet` true, `machine_shape` `NvidiaTeslaT4`, `dataset_sources` `[]`.

1. Poll primary quota. If GPU remaining is 0.00h, stop. No kernel push.

```bash
artifacts/kaggle_accounts/kaggle_as.sh primary quota
```

2. Push the gate once. The kernel on disk is the 50-point joint screen above, about **0.30–0.33 GPU-hours** of optimization for 15 prompts. `src/push_reno_gate_when_quota.py` reads this directory at push time when remaining is above 0, then refuses a second push once `artifacts/push_reno_gate_when_quota/status.json` says `pushed`. It does not call the secondary account and it does not push the resume kernels.

```bash
artifacts/kaggle_accounts/kaggle_as.sh primary kernels push -p notebooks/kaggle_short_reno_gate
```

3. After that gate session is idle (not `RUNNING` or `QUEUED`) and a fresh primary poll still shows GPU remaining above 0, push the texture-resume kernels in this order, once each. `src/push_texture_resume_after_gate.py` does this and will not push the gate. These two kernels finish the 29 missing texture validation pairs. They are not the Equal-cat score.

```bash
artifacts/kaggle_accounts/kaggle_as.sh primary kernels push -p artifacts/kaggle_teacher_expscale_resume_r1/shard0
artifacts/kaggle_accounts/kaggle_as.sh primary kernels push -p artifacts/kaggle_teacher_expscale_resume_r1/shard1
```

Mounts, also listed in `artifacts/dec5_kernel_push_ready_2026-12-01.json`: shard 0 reads `/kaggle/input/notebooks/alinikkhah2001/reno-teacher-expscale-0-of-2/teacher-expscale-shard-0-of-2/dataset` with kernel source `alinikkhah2001/reno-teacher-expscale-0-of-2`; shard 1 uses the matching `1-of-2` path and source.

### Noun gate

Download the gate output under `/kaggle/working/short_reno_gate/` as soon as that session is idle. Read the three **best** PNGs. The resume kernels do not produce these frames, so this read does not wait on shard 0 or shard 1 finishing. Judge the best frame against the identity frame. An ImageReward or weighted-loss drop is not a pass.

Before that noun Read, put the already-landed teacher PNGs beside the matching gate bests. The helper only copies. It does not generate, it does not load SD-Turbo, and it does not change the 15 prompts. The bird, square tin, and volcano are not in the teacher set, so this folder is context, not a pass and not a skip.

```bash
.venv-tto/bin/python src/export_gate_teacher_vs_short_gate.py --gate-dir <download>
```

Output is `artifacts/gate_teacher_vs_short_gate_2026-12-05/<prompt_id>/` with `gate_best.png` next to each `teacher__<seed>.png`. A 10-point `plan.json` copies nothing. Without `--gate-dir` the script prints the four prompt ids and exits.

### Optional warm-start (not this push)

Step 2 still draws `torch.randn((1, 4, 64, 64))` and runs 50 points from that noise. `src/push_reno_gate_when_quota.py` does not read a warm-start file. Do not point the autopush at `teacher.npy`.

A later kernel or a resume may start from the landed teacher latent where both `initial.npy` and `teacher.npy` already exist. Regenerate the path map with:

```bash
.venv-tto/bin/python src/export_gate_teacher_warmstart.py
```

The map is `artifacts/gate_teacher_warmstart_2026-12-05/mapping.json`. `teacher.npy` is the optimized latent, the same tensor as the teacher best latent, stored as float32 with shape `(4, 64, 64)`. A future init unsqueezes the leading dimension to `(1, 4, 64, 64)`. `initial.npy` is the Gaussian that teacher run started from. It is in the map so the pair can be checked. It is not the warm-start.

The overlap is the four prompts that already have those files: `color_val:12` (two seeds), `color_val:281`, `shape_val:91`, and `texture_val:30`. Bird, square tin, and volcano are absent from the map, so this path cannot replace the from-scratch noun gate.

The optional follow-on is `notebooks/kaggle_short_reno_gate_warmstart` (`alinikkhah2001/reno-short-multireward-gate-warmstart-v1`). It uses this same 50-point joint recipe. For those four prompt ids it loads one `teacher.npy` and unsqueezes `(4, 64, 64)` to `(1, 4, 64, 64)`. Every other prompt, including the bird, the square tin, and the volcano, stays `torch.randn`. Push that directory by hand only after this from-scratch gate is downloaded and a Read fails on an overlapping prompt. The command is in that directory's README. This autopush does not call it.

Loading `teacher.npy` does not record a pass. On `color_val:12` the local noise init and both teacher best frames left the book non-brown; the saved indices are 46 and 48, so a resume would spend new steps at the end of that budget instead of drawing another Gaussian. On `color_val:281` the teacher frame already shows signal housings and the local noise init showed lanterns, so the mapped latent starts in the other basin. `shape_val:91` already shows the tiger and the kitten. `texture_val:30` shows glass and does not show a distinct plastic container. None of that is Equal-cat, and none of it clears 0.6135.

All three must pass. One miss fails the gate, and the 180-image job stays unstarted.

| Prompt | Best frame must show | Fail |
| --- | --- | --- |
| `color_val:136` | a bird, distinct from the blue bear | no bird, or only a bear |
| `shape_val:83` | a square tin (flat sides), distinct from the round cookie | round tins or lids, or a cookie with no square tin |
| `shape_val:181` | a conical volcano that is its own object, separate from the pyramidal mountain | one fused peak, or no cone |

### Preflag before that Read

The 15 official prompt strings in this notebook stay as they are. Failure labels live in `artifacts/gate_binding_failure_labels_2026-12-01/labels.json` (free OpenRouter, not a replacement prompt list). After the download, run the CPU preflag before Read and before any BLIP command. It does not load SD-Turbo or CLIP.

```bash
.venv-tto/bin/python src/analyze_reno_gate_scores.py \
  --scores <download>/scores.json \
  --images <download>/images \
  --labels artifacts/gate_binding_failure_labels_2026-12-01/labels.json \
  --out artifacts/gate_noun_preflag_<date>
```

`blip_allowed` stays false while any required PNG is missing, while no Read sidecar exists, or while the heuristic predicts a miss. A drop in weighted loss is stored as `reward_dropped_still_not_a_pass` and is not a pass. The pixel checks flag a missing or nested color, weak axis-aligned edges on `shape_val:83`, a single skyline peak on `shape_val:181`, or a string of bright-surround yellow boxes on `color_val:281`. That last flag is the lantern failure from the 2026-12-01 Read of `artifacts/short_tto_mps_v3/images/01_identity.png` and `01_best.png`. Snow there is overcast (luma near 179), so the screen uses lower-half snow rather than strict white, and it does not treat a frame-sized color box as nesting. Dark signal housings stay `needs_read`. The check cannot confirm a stoplight, a bird, a tin, or a volcano, so `needs_read` is not a pass.

Each row of `scores.json` logs `joint_best_idx` and `ir_best_idx`. `joint_best_idx` is the saved latent. `ir_best_idx` is the ImageReward-only argmin and is logged even when the two indices match. On the already-Read v2 pair `shape_val:181`, the best frame has four skyline peaks (`needs_read`) and still has no volcano: the peak count is the pyramid, a mound, and ridges of one snow mountain. A peak count of two or more is not a pass. The table above is still the noun gate. Do not pass `--read-json` until those three best PNGs have been Read.

### 180-image BLIP

Only after all three nouns pass, generate the 12 manifest seeds (5 prompts × 12 seeds × 3 categories = 180 PNGs) with the same joint 50-point trajectory. The kernel is `notebooks/kaggle_equal_cat_180` (`alinikkhah2001/reno-equal-cat-180-v1`). It is not on the gate autopush. Put `noun_gate_pass.json` in that directory before the push; without it a CUDA session refuses before SD-Turbo downloads.

Measured T4 optimization time for that grid is **3.606 h** at the median and **4.015 h** at the max. Gate plus this grid is **3.907–4.349 GPU-hours**, 13.0–14.5% of the weekly **30.00h**, leaving **25.651 h** at the max pair time. Model load, BLIP scoring, and the texture-resume kernels are outside that figure. The 9-hour wall is a deadline. The flat list is `artifacts/equal_cat_blip_vqa_followon/seed_grid.json` (`generate_now` false until that noun pass). After the download, stage with `equal_cat_180_entry.py --stage-blip`, then print and run the CUDA scorer. Do not run it on MPS, and do not run it while `short_tto_mps_v3` is alive.

```bash
.venv-tto/bin/python src/equal_cat_blip_vqa_followon.py --print-score-command
```

`<OUT>` in that printout is one new absolute `prepare_run` directory per category. Equal-cat is the mean of the color, shape, and texture means. It clears **0.6135** only when that mean is above 0.6135. The fifteen Phase A images are not that mean.

The local readiness check is `.venv-tto/bin/python src/equal_cat_blip_vqa_followon.py --dry-run`. It loads spaCy and reads the checkpoint zip header. It does not score images.

## Local CPU check

`python notebooks/kaggle_short_reno_gate/short_reno_gate_entry.py` writes `artifacts/kaggle_short_reno_gate_dryrun/plan.json` and stops before clone or download. It imports torch only to ask whether CUDA exists. It does not open MPS.
