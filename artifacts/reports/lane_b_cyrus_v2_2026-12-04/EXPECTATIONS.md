# Lane-B cyrus v2 — runtime & expected improvement (honest)

## What this run is
Joint 50-pt ReNO on **7 clear-feat prompts** (+ multiseed on bird/tin/volcano), wall **10h**, checkpoints under `clear_feat_longrun/`, TensorBoard scalars in `clear_feat_longrun/tb/`.

**Not** mapper training. **Not** Equal-cat BLIP-VQA.

## Runtime estimate (from short-gate calibrate ~1.96 min/prompt on same stack)
| Phase | Estimate |
|-------|----------|
| Load + smokes | ~5–8 min |
| Baseline 7 prompts | ~14 min |
| + multiseed extras (K=4 nouns) | ~+15–20 min → **~0.5–1 h** to first full artifact set |
| Extra seed rounds | fill until **~10 h** wall or failure budget |
| Quota headroom on cyrus | ~19.3 h remaining; 10 h wall fits |

If ERROR in first 15 min → stop (failure budget); do not expect 9h junk.

**v2.1 (nested work-dir fix):** after `baseline_finished`, round 1 must print
`work_dir /kaggle/working` + `reuse_loaded_models` (or a full reload that still
loads from `/kaggle/working/reno`). Must **not** hit
`unexpected source for RewardStableDiffusion` / `failure budget exhausted` with
hours remaining. See `ROUND_NESTED_WORKDIR_FIX.md`.

## Improvement vs M1 / M2 / M3 / current
| Method | Equal-cat BLIP-VQA | What Lane-B changes |
|--------|-------------------:|---------------------|
| Random | **0.6135** | — |
| Teacher (joint ReNO) | **~0.7427** | Lane-B **generates more teacher-like trajectories** for selection/Read |
| M1 | 0.5890 | **No direct lift** — does not retrain M1 |
| M2 | 0.5881 | **No direct lift** |
| M3 | 0.5403 | **No direct lift** |
| Short gate (steps 2–3) | n/a (15 traj) | Lane-B adds **more seeds / clear-feat subset** for local BLIP-rr + Read |
| Offline BLIP-rr (prior) | not Equal-cat | Same post-process may apply to Lane-B outputs |

**Expected numerical Equal-cat delta from this longrun alone: none until** download → BLIP pick → noun Read pass → equal-cat 180 + CUDA BLIP.

What we *can* expect if the run stays healthy:
- Downloadable PNGs, latents, `scores.json`, `REPORT.md`, TB events
- Better chance of a **visual_pass** on bird/tin/volcano than a single short-gate seed
- Still **fail-closed** on claiming >0.6135 without the sealed eval

## TensorBoard
- Events written to `/kaggle/working/clear_feat_longrun/tb/` during the run
- After COMPLETE: download then `tensorboard --logdir artifacts/kaggle_cyrus_longrun_v2_download/.../tb`
- Kaggle UI TB is for interactive sessions; batch Save & Run All → use downloaded event files
