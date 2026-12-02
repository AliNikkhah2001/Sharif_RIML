# reno-short-multireward-gate-warmstart-v1

Dec 5 **fallback**. Not the autopush target.

`src/push_reno_gate_when_quota.py` still pushes `notebooks/kaggle_short_reno_gate` (`alinikkhah2001/reno-short-multireward-gate-v1`). That kernel draws `torch.randn((1, 4, 64, 64))` for all 15 prompts. Do not point the watcher at this directory, and do not pass `teacher.npy` into that push.

## When to push this one

Push it by hand only after all of the following are true:

1. Primary GPU remaining is above 0. TPU hours are not a substitute. Do not push while remaining is 0.00h.
2. The from-scratch 50-point gate has finished and its output has been downloaded.
3. A Read of that download fails on one or more of the four overlapping prompts: `color_val:12`, `color_val:281`, `shape_val:91`, `texture_val:30`.

Do not push this kernel because the bird, the square tin, or the volcano failed. Those three prompts have no landed `teacher.npy`. This run still draws them with `torch.randn`. A miss on `color_val:136`, `shape_val:83`, or `shape_val:181` is not a reason to spend this session.

Loading `teacher.npy` does not record a pass. Fifteen images are not Equal-cat. Random remains **0.6135**. `clears_random_0_6135` stays false until a later 12-seed official score says otherwise.

## Same 50-point recipe

Joint `reno_teacher.run_trajectory`, **50 points** (49 SGD steps, lr 5, momentum 0.9, Nesterov, grad clip 0.1, guidance 0, one step, 512). Rewards: HPS 5, ImageReward 1, CLIP 1, PickScore 0.05. The saved frame is the joint weighted-loss argmin. ImageReward alone is logged and is not the saved latent.

About **0.30–0.33 GPU-hours** of optimization for 15 prompts, same timing basis as the from-scratch gate. The session wall stays 9 hours.

## How z0 is chosen

| Prompt | z0 |
| --- | --- |
| `color_val:12`, `color_val:281`, `shape_val:91`, `texture_val:30` | bundled `teacher.npy` |
| the other 11, including bird, square tin, and volcano | `torch.randn`, schedule seed `1 + 17 * index` |

`teacher.npy` on disk is float32 with shape `(4, 64, 64)`. The 4 is the latent channels, not a batch. The entry does `np.expand_dims(array, 0)` so the tensor is `(1, 4, 64, 64)`, then moves it to CUDA float16 the same way the randn latent is moved. A stack of two seeds, shape `(2, 4, 64, 64)`, is refused. `initial.npy` is not the warm start.

`color_val:12` has two landed teachers. The trajectory batch is 1, so one file is loaded. The rule is the higher `best_index`, then the smaller seed integer. That selects seed `9261708279818731131` (best index 48). Seed `821832794046793267` (best index 46) is recorded as unused and is not concatenated. This choice is not a claim that either frame shows a brown book.

The four arrays live in `teacher_latents/` next to this notebook, with `teacher_latents/manifest.json`. `dataset_sources` is empty. Hashes are the mapping hashes from `artifacts/gate_teacher_warmstart_2026-12-05/mapping.json`.

## Manual push

From the repo root, after the from-scratch noun Read has failed on an overlapping prompt and a fresh quota poll shows GPU remaining above 0:

```bash
artifacts/kaggle_accounts/kaggle_as.sh primary quota
artifacts/kaggle_accounts/kaggle_as.sh primary kernels push -p notebooks/kaggle_short_reno_gate_warmstart
```

Confirm `kernel-metadata.json` first: `enable_gpu` true, `enable_tpu` false, `enable_internet` true, `machine_shape` `NvidiaTeslaT4`, `dataset_sources` `[]`, id `alinikkhah2001/reno-short-multireward-gate-warmstart-v1`.

Do not run that push from `src/push_reno_gate_when_quota.py`. Do not push `alinikkhah2001/reno-short-tto-priority-v1` in its place.

## What a CUDA run writes

Under `/kaggle/working/short_reno_gate_warmstart/`:

| File | Contents |
| --- | --- |
| `plan.json` | Same joint budget as the from-scratch gate, plus one `z0_init` row per prompt. |
| `images/NN_identity.png` | Decode of z0. For a warm start this is the teacher latent, not a fresh Gaussian. |
| `images/NN_best.png` | Argmin of the joint weighted loss after 50 points. Not a binding verdict. |
| `images/NN_latents.pt` | `z0`, `z_best`, `z_final`, and `z0_init`. |
| `scores.json` | Schema `short-reno-gate-warmstart-scores-v1`. `noun_gate.visual_pass` stays null. |

`phase_a_passed` stays null. A loss drop is not a pass. This scores file is not the from-scratch gate's `short-reno-gate-scores-v2` file, and `src/analyze_reno_gate_scores.py` should stay pointed at the from-scratch download.

## Local CPU check

From the repo root. Writes `artifacts/kaggle_short_reno_gate_warmstart_dryrun/plan.json` and stops before clone or download. It imports torch only to ask whether CUDA exists and to run the manufactured joint-vs-ImageReward check on CPU tensors. It does not open MPS and it does not load SD-Turbo.

```bash
.venv-tto/bin/python notebooks/kaggle_short_reno_gate_warmstart/short_reno_gate_warmstart_entry.py
```
