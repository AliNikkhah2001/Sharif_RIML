# reno-equal-cat-180-v1

180-image generator for the equal-cat mean. It runs only after the Phase A noun gate passes. It is not on the gate autopush.

Recipe, same as `notebooks/kaggle_short_reno_gate`: joint ReNO, **50 points / 49 updates**, SGD lr 5, momentum 0.9, Nesterov, grad clip 0.1, guidance 0, one step, 512, HPS 5 / ImageReward 1 / CLIP 1 / PickScore 0.05. Saved frame is the joint weighted-loss argmin. Seeds are the 12 `noise_seeds` already on each of the 15 validation prompts (digest `1baef4609b6c…`). Phase A seeds (`1 + 17 * index`) are not these seeds.

Random remains **0.6135**. This kernel sets `ran_vqa` false and `clears_random_0_6135` false. It does not run BLIP.

## When to push

All of these, in order. Stop at the first miss.

1. Primary GPU remaining is above 0. The 2026-12-01 card is **0.00h** of **30.00h** until `2026-12-05T00:00:00`.
2. The 50-point gate has been downloaded and the three best PNGs have been read: a bird on `color_val:136`, a square tin on `shape_val:83`, a separate conical volcano on `shape_val:181`.
3. `noun_gate_pass.json` sits in this directory (it is uploaded with the kernel) and `phase_a_passed` is true. A reward delta is not a pass. `clears_random_0_6135` in that file stays false.

```bash
artifacts/kaggle_accounts/kaggle_as.sh primary kernels push -p notebooks/kaggle_equal_cat_180
```

`src/push_reno_gate_when_quota.py` does not push this directory. Pushing before the pass file exists starts a GPU session that exits at `refused_noun_gate` and still spends a short slice of quota.

## GPU hours against the weekly 30h

From 1667 warm joint `timing.json` files. Optimization only. Model load, official BLIP-VQA, and the texture-resume kernels are not in these numbers.

| Piece | p50 | p90 | max |
| --- | ---: | ---: | ---: |
| Phase A, 15 prompts | 0.301 h | 0.310 h | 0.335 h |
| This grid, 180 images | 3.606 h | 3.714 h | 4.015 h |
| Both | 3.907 h | 4.024 h | 4.349 h |
| Left of 30.00 h | 26.093 h | 25.976 h | 25.651 h |

Both pieces are 13.0% of the weekly total at the median and 14.5% at the max. The session wall is 9 hours and is a deadline, not the planned spend. One Tesla T4 session can hold the 180 loop if it exits when the loop finishes.

## What a CUDA run writes

Under `/kaggle/working/equal_cat_180/`:

| File | Contents |
| --- | --- |
| `images/{category}/{prompt_id}__{seed}_best.png` | Joint argmin. `prompt_id` uses `_` in place of `:`. This is the BLIP source PNG. |
| `images/..._identity.png` | Point 0, for inspection. Not a BLIP row. |
| `images/..._best.pt` | `z0`, `z_best`, `z_final`. |
| `layout.json` | 180 `ImageEntry` records: method `reno_joint_50`, manifest `group_id`, `question_id` in adapter sort order. |
| `summary.json` | `cuda_complete` only when all 180 best PNGs exist. `equal_cat_scored` stays false. |

## After the download

Stage three official runs, then score. Staging copies PNGs. It does not generate and it does not call BLIP.

```bash
.venv-tto/bin/python notebooks/kaggle_equal_cat_180/equal_cat_180_entry.py \
  --stage-blip \
  --images <download>/equal_cat_180 \
  --dest <new-absolute-dir>
```

That writes `<dest>/color-reno_joint_50`, `shape-reno_joint_50`, and `texture-reno_joint_50`, each with `samples/<literal prompt>_<question_id>.png`. Then:

```bash
.venv-tto/bin/python src/equal_cat_blip_vqa_followon.py --print-score-command
```

`<OUT>` is one of those three directories. Equal-cat is the mean of the three category means. It clears **0.6135** only when that mean is above 0.6135.

## Local CPU check

```bash
.venv-tto/bin/python notebooks/kaggle_equal_cat_180/equal_cat_180_entry.py
```

Writes `artifacts/kaggle_equal_cat_180_dryrun/plan.json` and stops before clone or download. On Darwin it does not import torch, so it does not open MPS beside `short_tto_mps_v3`.
