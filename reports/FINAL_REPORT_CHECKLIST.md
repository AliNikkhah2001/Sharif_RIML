# Final report checklist (fill when runs complete)

## Live gates (poll Kaggle)

- [x] Teacher test shard 0/2 COMPLETE + downloaded (89 pairs)
- [x] Teacher test shard 1/2 COMPLETE + downloaded (91 pairs)
- [x] Merge → `artifacts/teacher_test_180_v1` (180 records, compare `train-validation-to-test`)
- [x] Upload public dataset `alinikkhah2001/teacher-test-180-v1` (records.zip + pairs.zip)
- [x] `heldout-eval-pipeline-heldoutv9` COMPLETE with 720 images + `generation.json` (+ `m3_failures.json`)
- [x] Download held-out images → `artifacts/heldout_complete_v9/`
- [x] Official BLIP-VQA follow-up `heldout-vqa-followup-vqav9` COMPLETE (12 runs; summary in `artifacts/kaggle_vqa_v9_primary/`)
- [x] Fill Main Results category VQA table from `artifacts/heldout_equal_cat_complete_20261203/EQUAL_CAT.json` (vqav9 + repaired M3; Recovery withheld: no teacher_gain_gate)
- [x] Equal-category overall means + Discussion cites audited VQA (M1/M2/repaired M3 ≤ random; repaired M3 = 0.5403)
- [x] Original M3 (val MSE 1587.7, soft-fail) marked historical; published M3 is schedule-fixed + $x_0$ retrain (val MSE 0.0806)
- [x] FID marked unavailable (no approved reference/protocol)

## Numbers allowed in Main Results only from artifacts

| Slot | Source file | LaTeX hook |
|---|---|---|
| VQA by category×method | held-out `*vqa*.json` / `eval_report.json` | `results/auto/heldout_vqa_by_category.tex` |
| Recovery % | same + gate threshold | `results/auto/heldout_recovery.tex` |
| Latent MSE/cosine | held-out latent metrics | `results/auto/heldout_latent_mse_cosine.tex` |
| Latency/memory | `eval_report.json` | `results/auto/heldout_latency_memory.tex` |
| FID | only if protocol defensible | `results/auto/heldout_fid.tex` |
| Qualitative ×12 | held-out PNGs | `QUALITATIVE_PANEL_PLAN.md` |

## Already ready (cite now; not Main Results)

- [x] Mapper selection val MSE — `results/main_results_fillin.tex` / `figures/measured/mapper_selection_val_mse.pdf`
- [x] Path 2–5 suite val MSE — `figures/measured/path{2,3,4,5}_suite_val_mse.pdf`
- [x] Prior-art appendix — `prior-art-samples.tex` + `figures/prior_art/`
- [x] Path hypotheses TikZ — `path-1.tex` … `path-5.tex`
- [x] Inventory — `results/measured_inventory.md`
- [x] Bottleneck-MLP train/val diagnostic (2026-12-01) — **complete-but-not-promote**; memorization (train MSE ↑, val ≈ identity / worse); wired in `results/bottleneck_mlp_train_val_2026-12-01.tex`; figures under `figures/bottleneck_mlp_train_val/`; source `artifacts/reports/bottleneck_mlp_train_val_2026-12-01/REPORT.md`. **Not** sealed Equal-cat BLIP; does **not** clear 0.6135; Phase A–D slots stay empty.

## Build

```bash
make -C reports variant1
```

Regenerate measured tables/plots:

```bash
.venv/bin/python artifacts/_prepare_report_measured.py
```

## Do not

- Invent VQA / recovery / FID / latency
- Rank methods from validation MSE alone
- Treat M3’s huge val MSE as an image-quality ranking without held-out scores
- Fill Main Results from the Dec 5 Phase A screen. Fifteen images are not the equal-cat mean.

## Dec 5 equal-cat path (goal still open)

Full commands and the pass table are in `notebooks/kaggle_short_reno_gate/README.md`. Order:

1. Primary quota. Stop if GPU remaining is 0.00h. TPU is not a substitute.
2. Push `notebooks/kaggle_short_reno_gate` once (`alinikkhah2001/reno-short-multireward-gate-v1`, NvidiaTeslaT4, TPU off). The screen is joint ReNO, 50 points / 49 updates, the same recipe as the landed teacher. Fifteen prompts are about 0.30–0.33 GPU-hours of optimization.
3. After that session is idle and GPU remaining is still above 0, push texture-resume shard 0, then shard 1. Those kernels finish the teacher export. They are not the score.
4. Noun gate on the gate **best** PNGs. All three must pass: a bird on `color_val:136`, a square tin on `shape_val:83`, a separate conical volcano on `shape_val:181`. One miss stops the path. A reward delta is not a pass.
5. Only after that pass, write `noun_gate_pass.json` into `notebooks/kaggle_equal_cat_180` and push that kernel once. It is the same 50-point joint trajectory, 12 seeds × 15 prompts. Optimization is **3.606–4.015 GPU-hours**. Gate plus this grid is **3.907–4.349 GPU-hours** of the weekly **30.00h** (about **25.7 h** left at the max, before model load, BLIP, and texture-resume). It is not on the gate autopush. Then stage the download with `equal_cat_180_entry.py --stage-blip` and run the command printed by `.venv-tto/bin/python src/equal_cat_blip_vqa_followon.py --print-score-command`. Equal-cat clears **0.6135** only if the mean of the three category means is above 0.6135.

Preflight print (no push, no SD-Turbo): `.venv-tto/bin/python src/riml_goal_status.py`.
