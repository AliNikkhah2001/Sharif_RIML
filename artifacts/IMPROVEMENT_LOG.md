# Mapper improvement log

## Problem (heldoutv9 / vqav9)
- Qualitative panels: M1/M2 visually near **random**; teacher clearly different.
- Pixel PSNR vs random ~17–22 dB (M1/M2) vs ~10 dB (teacher).
- Latent MSE: random 0.04077, M1 0.04071, M2 0.04067; correction cosine ~0.05.
- VQA equal-cat: random 0.6135, teacher 0.7427, M1 0.5890, M2 0.5881.
- Prior selected M1/M2 beat identity val MSE by only ~0.3% (0.04139 vs 0.04152); best at epoch 2 then overfit.

## Interventions tried
1. Free disk; sparse checkpoints (`snapshot_every_steps`); hardlink snapshots.
2. FiLM `depth` stacking; larger width (64–256); longer epochs (120–200); WD/LR sweeps (`mapper_sweep_improved_v1`).
3. MPS float64 eval crash fixed (reduce on CPU).
4. Collapse diagnosis + `cosine_weight` / `zero_init_output` (`improved_v2`) — still stuck at identity.
5. Dual-account Kaggle GPU: primary trials 0–1 + secondary 2–3 of improved_v1.

## Root-cause findings (measured)
| Check | Result |
|---|---|
| Single-example overfit | map MSE → 0 (architecture can represent) |
| Linear / 1NN / mean-delta probes | all **worse** than identity on val |
| Full-set training | net_abs collapses ~0 by step 50; loss≈1.0 (predict mean) |
| Zero-init + cosine (8 ep) | val MSE ≡ identity (rel improve ~3e-5) |
| **Within-prompt** seed split (10 train / 2 test seeds, same 90 prompts) | best rel improve **0.06%** vs identity; train MSE never fits |
| **Single-prompt** 12-seed memorize | MSE **0.043 → 0.011** (architecture OK when text fixed) |
| **Per-category** (30 prompts) color/shape/texture | val improve ≤**0.1%** — still collapses across prompts |
| **NN prompt-specific adapters** (fit each train prompt, retrieve at val) | val MSE **0.054** vs identity 0.0415 (**worse**) |
| Export size | **90 train + 15 val prompts** (1080/180 rows via 12 seeds); **0 text overlap** |
| Teacher records | scalar reward trace only — **no intermediate latents** for step-wise distill |

**Conclusion:** feedforward `(z, text) → Δ` can fit one prompt’s seeds but **does not transfer across prompts** on this 90-prompt export. Capacity/epochs/category splits cannot fix it. Need test-time ReNO (full or short) or far more teacher prompts.

## Next actions (to get satisfying held-out/VQA)
1. Finish Kaggle improved_v1 runs (confirm plateau) — **do not promote**.
2. **Data scaling (in progress):** exploratory manifest `artifacts/t2i_compbench_exploratory_scale_v1.json` — **180 train + 45 val prompts** (2× unique texts), 4 seeds → 900 pairs; teacher notebooks built under `artifacts/kaggle_teacher_exploratory_scale_v1/`.
3. **Prepared next tier:** `artifacts/t2i_compbench_exploratory_scale_v2.json` — **300 train + 75 val prompts**, 4 seeds → **1500 pairs**; prebuilt 4-way teacher shards under `artifacts/kaggle_teacher_exploratory_scale_v2/` (`expscalev2`) so launch is immediate when slots free.
4. After teacher GPUs free: run exploratory teacher shards → export → retrain M1 or pivot to reward/TTO if collapse persists.
5. **Synthetic expansion pipeline ready:** `src/synthetic_prompt_expansion.py` can emit controlled template-recombined prompt pools now and supports an OpenAI-compatible API mode when credentials are available. Initial template pool written to `artifacts/synthetic_prompt_pool_template_v1.json` with **120 prompts/category**.
6. **OpenRouter resumable pipeline COMPLETE (v1):** `src/openrouter_synthetic_pipeline.py` with tqdm progress, `state.json` checkpoints, JSONL accepted/rejected/events logs, auto-retry, resume-from-failure, and fail-fast on 401/402/403. Models: generator `openrouter/free`, auditor `nvidia/nemotron-3.5-lightning:free` (paid `gpt-4o-mini` / `deepseek-chat` blocked by account `402`; usage ≥ credits). Output: `artifacts/synthetic_prompt_pool_openrouter_v1.json` — **40/cat (120 total)**, 0 failures, 2 rejected, ~16.4 min.
7. Do **not** promote identity-collapse checkpoints from the 90-prompt export.

## Confirmed GPU results (improved_v1 — do not promote)
| Trial | Best val MSE | vs identity 0.041521 | Notes |
|---|---|---|---|
| `imp-m1-w128-d2` (150 ep) | **0.041412** @ ep2 | **+0.26%** | ep150 val 0.0577 (overfit) |
| `imp-m1-w256-d2` (120 ep) | **0.041455** @ ep3 | **+0.16%** | ep120 val 0.0590; larger width, still collapse |
- Artifacts: `artifacts/kaggle_mapper_improved_v1/primary_t{0,1}_metrics/metrics.json`

## Live status
- Primary COMPLETE: `mapper-export-trial-imp-m1-w128-d2` (logged above)
- Primary COMPLETE: `mapper-export-trial-imp-m1-w256-d2` (best at epoch 3; no promotion); teacher `reno-teacher-expscale-0-of-2` still QUEUED (180 train prompts / 4 seeds)
- Secondary RUNNING: `…-imp-m1-w128-d3` and `…-imp-m2-w128-d2` (batch GPU limit 2)
- Local MPS v1 stopped (matched GPU: best 0.041412 @ ep2)
- Exploratory scale v1 notebooks ready; exploratory scale v2 (4 shards, 1500 pairs) also prepared for immediate launch
- OpenRouter synthetic v1 COMPLETE → `artifacts/synthetic_prompt_pool_openrouter_v1.json` (40/cat)
- OpenRouter synthetic v2 COMPLETE → `artifacts/synthetic_prompt_pool_openrouter_v2.json` at **500/cat = 1500** (spend ~`$0.012` of `$5`). Merged pool: `artifacts/synthetic_prompt_pool_merged_v1.json` (**1979** unique).
- **Generation decision:** OpenRouter **images / image-prompt pairs will not help** the mapper (needs SD-Turbo ReNO `z0/text_emb/z*`). Text prompts are cheap inventory only. See `artifacts/synthetic_generation_decision_v1.json`. Teacher-ready synthetic manifest: `artifacts/t2i_synthetic_exploratory_manifest_v1.json` (120+30/cat × 4 seeds).
- Secondary `expscale-1` initially **ERROR** (`ImportError` relative import in stale embedded `real_teacher_dataset.py`). Rebuilt shards with fixed src + re-pushed; secondary `expscale-1` **RUNNING** (v2). `expscalev2-2` still on old embed until it errors/frees for re-push.
- Primary Kaggle OAuth token currently **auth-failing** from CLI (`Authentication required`); cannot poll/re-push primary until token refresh.
- Secondary mapper trials COMPLETE (log-recovered): `imp-m1-w128-d3` **0.041408**, `imp-m2-w128-d2` **0.041413** — **do not promote**.
---

## 2026-11-30 parallel campaign
- QA gallery: `artifacts/qa_gallery_v1/` — **120** stratified teacher images + contact sheet + loss hist + manual visual reviews.
- Method pivot note: `artifacts/research_method_pivot_hypernoise_v1.md` (HyperNoise amortization after scaled teacher).
- Report: `reports/results/improvement_campaign_2026-11-30.tex` + contact sheet figure.
- Secondary teachers monitored forever (`artifacts/kaggle_monitor_logs/forever_monitor.jsonl`); primary CLI auth still blocked.
- OpenRouter hardneg inventory run under `$0.05` cap → `artifacts/openrouter_hardneg_v1/`.

---

## 2026-12-01 agent recovery (Composer)
- Durable log: `research/notes/durable-results-log-2026-12-01.md`
- Primary CLI auth **restored** (`kaggle_as.sh primary`): `reno-teacher-expscale-0-of-2` and `-1-of-2` both **COMPLETE** (stale monitor had AUTH_OR_SSL).
- Landing expscale-0 output → `artifacts/kaggle_teacher_expscale0_primary_dl` (in progress).
- `short_tto_mps_v2` **RUNNING** locally (8 prompts × 10 IR steps); smoke visuals validated tire+bottle TTO lift.
- `hypernoise_merged_v3` finished: best val MSE **0.04155** vs identity **0.04175** — still **no promote**.
- Kaggle MCP `user-kaggle` unauthenticated; use CLI wrapper only.

---

## 2026-12-01 handoff continuation (measured)

- expscale-0 and expscale-1 primary zips verified (`unzip -t` clean). Full extract is **426** and **445** complete pairs. Earlier 11/12 counts were partial extracts.
- Generation itself stopped on the cooperative wall: status `interrupted` / `cooperative_deadline`. Train pairs **720/720**. Validation pairs **151/180** (missing 15 on shard 0, 14 on shard 1).
- Primary GPU quota **0.00h remaining** of 30.00h, refresh 2026-12-05T00:00:00. Secondary GPU also **0.00h**. Resume kernels were built and **not** pushed: `alinikkhah2001/reno-teacher-expscale-r1-0-of-2`, `alinikkhah2001/reno-teacher-expscale-r1-1-of-2`.
- CPU mount probe pushed and RUNNING: https://www.kaggle.com/code/alinikkhah2001/reno-expscale-mount-probe-cpu
- `short_tto_mps_v2` still on prompt 1/8 step 5/9 (IR 1.6674 → 1.8584). No latent pairs yet, so `amortize_tto_targets.py` has not trained. Watcher pointed at `artifacts/short_tto_mps_v2/images`.
- Visual gate on exploratory val samples (color/texture/shape) shows partial attribute binding, not a held-out VQA win. Equal-cat BLIP-VQA gate unchanged: random **0.6135**, teacher **0.7427**.

---

## 2026-12-01 ~03:27 mount path + partial export

- CPU probe `alinikkhah2001/reno-expscale-mount-probe-cpu` is **COMPLETE**. Listing: `artifacts/kaggle_expscale_mount_probe_cpu/mount_listing.json`. Measured dataset mount is `/kaggle/input/notebooks/alinikkhah2001/reno-teacher-expscale-0-of-2/teacher-expscale-shard-0-of-2/dataset` (manifest.json and pair bundles present; the 250-path cap stops before `records/` because those names sort after `pairs/`).
- Resume notebooks corrected and **not pushed**. Shard 0 uses the measured path. Shard 1 uses the same `/kaggle/input/notebooks/alinikkhah2001/...` pattern; shard 1 was not attached to this probe.
- GPU quota not re-polled. Still treat both accounts as **0.00h** until 2026-12-05. No GPU kernel pushed.
- `short_tto_mps_v2` still on prompt 1/8, last logged step 7/9 (IR 1.6674 → 1.8838). No latent pairs, so amortization did not train. Watcher pid 28199 is polling `artifacts/short_tto_mps_v2/images`.
- Partial export (records verified, not `mapper-real-export-v1`): `artifacts/mapper_export_expscale_partial_v1`. Train **720/720**, identity MSE **0.041981**. Validation **151/180**, identity MSE **0.041105**. All 29 missing pairs are texture validation. Within-prompt residual cosine is about **0.01**. Gate unchanged: random **0.6135**, teacher **0.7427**. No new images inspected.
- Stopped the old forever monitor (pid 9245). It was replacing `live_status.json` with a four-kernel stub after those kernels were already COMPLETE.

---

## 2026-12-01 ~03:52 reward tilt and identity/teacher pixels

- Goal unchanged: held-out Equal-cat BLIP-VQA still random **0.6135**, teacher **0.7427**. No new VQA score. No second MPS TTO (one device, v2 still stepping; a second SD-Turbo plus reward backward can stall v2). No synthetic LLM calls.
- `short_tto_mps_v2` finished prompt 1/8 `texture_val:132`. ImageReward **1.6674 → 1.8857** (Δ +0.218). Read: both frames already show a tire on a fluffy rug; the best image is a small reframe. Prompt 2/8 `color_val:281` was at step 3/9 (IR −0.5235 → 0.3525) at 03:52. One `*_latents.pt` only. Watcher pid **39755** (28199 had already exited) is waiting for 2 pairs before `artifacts/amortize_tto_v2`.
- CPU reward-tilt probe on `artifacts/mapper_export_expscale_partial_v1` (`src/reward_tilt_partial_probe.py`, summary `artifacts/reward_tilt_partial_v1/summary.json`). All 871 traces have positive reward-loss lift (train mean 16.28) but lift correlates only **0.16** with latent MSE. Best val MSE is reward-weighted FiLM **0.040986** vs identity **0.041105** (+0.29%, epoch 6). Uniform FiLM matches it. High-lift-only FiLM is +0.11%. Text-kernel residual is **0.051028** (worse). Gate `mse < 0.03` is false. Do not promote.
- Identity vs teacher decodes (CPU fp32, 1-step SD-Turbo) for three exploratory val seeds: `artifacts/expscale_identity_teacher_gate_2026-12-01/`. Color: teacher adds the missing blue cube (red band remains). Shape: teacher drops the tee. Texture: teacher clarifies the bottle and adds a leather wrap plus an extra jar. Pixel MSE 0.142 / 0.092 / 0.064. Teacher is not a uniform visual win on these seeds, and the 0.29% latent heads do not move pixels that far.

---

## 2026-12-01 ~04:04 TTO budget rank

- Goal unchanged: held-out Equal-cat BLIP-VQA random **0.6135**, teacher **0.7427**. No new VQA score. Reward-tilt FiLM not promoted.
- `short_tto_mps_v2` pid 59472 was on prompt 2/8 `color_val:281` step **7/9** (IR −0.5235 → **1.3182**). One latent pair. Watcher pid **39755** still at `pairs=1`. `artifacts/amortize_tto_v2` has not trained.
- The running 8 prompts are a torch seed-1 sample of the 15 mapper validation prompts (the vqav9 rows: 5 prompts × 12 seeds = 60 per category). **14/15 have no expscale teacher pair.** Only `texture_val:30` does (1 seed, latent MSE 0.040176, IR lift 1.804).
- `src/tto_budget_priority.py` over all **871** landed pairs. Exploratory val identity ImageReward loss: color **2.011** (n=60), shape 1.714 (60), texture 1.633 (31). Latent MSE is the other way: shape 0.04245, color 0.04154, texture 0.03767. Latent vs reward-lift correlation stays about **0.12–0.18**. On the three decoded seeds, pixel MSE 0.142/0.092/0.064 sits on latent MSE 0.04022/0.04019/0.03878. Latent MSE does not pick the visual gap.
- Read two teacher renders of the top complete-seed priority prompts. `color_val:158` seed `3200811688241611693`: yellow pen and blue highlighter are one fused object. `color_val:210` seed `9981077253030832442`: brown snake and a green cylinder are both present, with extra brown logs. Summary: `artifacts/tto_budget_priority_2026-12-01/summary.json`.
- Unpushed GPU draft, CPU-dry-run checked (`status=cpu_dry_run`, no model download): `notebooks/kaggle_short_tto_priority/` → `alinikkhah2001/reno-short-tto-priority-v1`. Plan: `artifacts/kaggle_short_tto_priority_dryrun/plan.json`. Targets the 15 gate prompts, color first. Not pushed. GPU quota not re-polled.

---

## 2026-12-01 ~04:18 second latent and amortize preview

- Goal unchanged: held-out Equal-cat BLIP-VQA random **0.6135**, teacher **0.7427**. No new VQA score. Primary GPU re-polled: **0.00h** remaining (used 32.95h / 30.00h), refresh 2026-12-05. Kernel not pushed.
- `short_tto_mps_v2` finished prompt 2/8 `color_val:281`. ImageReward **−0.5235 → 1.4287** (Δ +1.952). Read: identity is a snowy street of street lamps and a van, with no traffic signal. The best frame adds one yellow traffic light in the foreground and drops the van. The other yellow lights are still street lamps. Prompt 3/8 `shape_val:181` was at step 1/9. Watcher 39755 trained `artifacts/amortize_tto_v2` on 2 pairs without a restart.
- In-sample val MSE (n=2, train=val): identity **0.000243**, amortized **0.000179**, relative **26.3%** at epoch 79. Smoke on 1 pair was **42.0%** (1.43e-5 vs 2.47e-5). Per pair, texture 24.3% and color 27.7%. Residual stays ~0.0002. Not a promotion and not the VQA gate.
- Preview `src/heldout_amortize_preview.py` → `artifacts/heldout_amortize_preview/plan.json`. SD-Turbo decode of the amortized latent is deferred while v2 holds MPS. BLIP-VQA weights are not local. Kernel metadata pins NvidiaTeslaT4, TPU off, empty dataset sources, color-first 15 prompts.

---

## 2026-12-01 ~04:30 amortize holdout code, BLIP file, protocol

- Goal unchanged: held-out Equal-cat BLIP-VQA random **0.6135**, teacher **0.7427**. No new VQA score. No new images Read. Decode still deferred (MPS held by `short_tto_mps_v2` pid 59472, prompt 3/8 `shape_val:181` step 4/9, IR 1.4726 → 1.8122). GPU quota not re-polled and no kernel pushed.
- Amortize code `amortize-tto-targets-v2` keeps n&lt;4 in-sample and, at n≥4, holds out the last n//4 stems. Watcher restarted as pid **47765**. Seeded n=2 fit: identity **2.426e-4**, best **1.596e-4**, relative **34.2%** (epoch 80). Previous unseeded **26.3%** checkpoint kept at `best_pre_v2.pt`. The relative bump is the same two pairs, not a holdout. Residual ~1.6e-4 versus teacher validation identity MSE **0.041105**.
- BLIP-VQA file verified on disk (1,446,244,375 bytes, MD5 `b9f70c47b9d18477a31fd65f5fa364a1`) and not loaded. Official `BLIP_vqa.py` still requires CUDA; spaCy `en_core_web_sm` is not installed.
- ImageReward-only 10-step Adam is a probe. Teacher 0.7427 is the four-reward 50-point SGD run. Record: `artifacts/ir_only_vs_reno_protocol_2026-12-01.json`. Dec 5 push list, still unpushed: `artifacts/dec5_kernel_push_ready_2026-12-01.json`.

---

## 2026-12-01 ~14:08 v2 finished, holdout amortize loses, six frames Read

- Goal unchanged: held-out Equal-cat BLIP-VQA random **0.6135**, teacher **0.7427**. No new VQA score. `clears_random_0_6135` false.
- `short_tto_mps_v2` **finished** at 07:09 local. **8/8** ok. Mean ImageReward 0.644 → 1.552 (Δ **+0.908**), all eight improved. Eight `*_latents.pt`.
- Holdout amortize on those eight (`artifacts/amortize_tto_v2/summary.json`): train 6 / val 2 (`color_val:136`, `texture_val:207`). Identity val MSE **9.079e-5**, best **9.998e-5**, relative **−10.1%** at epoch 22. The prior **+34.2%** was in-sample on n=2. Do not promote.
- Read this turn: mountain/volcano partial; wallet/window is the clearest split; cookie/tin Δ+2.30 adds round tins and no square tin; tiger/kitten stays a striped cub; bird/bear holdout still has **no bird**; bracelet/jacket is a crop of an already-matching frame.
- `short_tto_mps_v3` pid **3931** started 14:02 (12 prompts, 8 steps, seed 2) and blocks `--decode`. At 14:08 it was on prompt 1/12 `color_val:193` step 0/7. Watcher pid **4029** waits for 4 v3 pairs. Six of the twelve prompts repeat v2. Union with v2 covers 14/15 validation prompts (`texture_val:30` absent).
- Primary quota re-poll **failed**: `kaggle_as.sh primary quota` → Authentication required. Last good figure remains **0.00h** until 2026-12-05. No kernel pushed.

---

## 2026-12-01 ~14:17 auth repaired, union waiter up, multi-reward plan only

- Goal unchanged: held-out Equal-cat BLIP-VQA random **0.6135**, teacher **0.7427**. No new VQA score. No new images Read. `clears_random_0_6135` false.
- `short_tto_mps_v3` pid **3931** left running. At 14:16 it was prompt **1/12** `color_val:193` step **1/7** (IR 0.5446 → 0.5860). Finished latent pairs: **0**. Watcher pid **4029** still `pairs=0`.
- Primary OAuth refreshed via `session_manager.refresh_primary` (refresh token in `~/.kaggle/credentials.json`). Re-poll succeeded: GPU **0.00h** remaining (used 32.95h / 30.00h), TPU 20.00h, refresh **2026-12-05**. No kernel pushed.
- Union waiter (`src/amortize_tto_union.py --watch`) waits for `artifacts/short_tto_mps_v3/summary.json`, then dedupes v2+v3 by `prompt_id` and fits on CPU. It is a control. v2 holdout was **−10.1%**. It is not expected to clear 0.6135. The first process (31775) died when its agent shell was aborted; restarted detached as pid **34340** at 14:18.
- Next Equal-cat screen is `artifacts/short_reno_gate_plan/plan.json`: 15 gate prompts, joint ReNO, **10** points, weights HPS 5 / ImageReward 1 / CLIP 1 / PickScore 0.05. Not the ImageReward kernel. Local CLIP ViT-H-14 (3.7GB) was not loaded while v3 holds unified memory.

---

## 2026-12-01 ~14:26 ReNO gate notebook staged, no push

- Goal unchanged: held-out Equal-cat BLIP-VQA random **0.6135**, teacher **0.7427**. No new VQA score. `clears_random_0_6135` false. `goal_complete` false.
- Auth stays the 14:11 repair. GPU quota was not re-polled. Last figure remains **0.00h** until 2026-12-05. No kernel pushed.
- `short_tto_mps_v3` pid **3931** left running. Finished latent pairs: **0**. One partial, `00_latents.partial.pt`. Log tail is prompt **1/12** `color_val:193` step **3/7**. No images decoded. Watcher **4029** and union waiter **34340** left running. The union fit remains a control.
- Push-ready screen, not executed on GPU: `notebooks/kaggle_short_reno_gate` (`alinikkhah2001/reno-short-multireward-gate-v1`, T4, TPU off). CPU dry run wrote `artifacts/kaggle_short_reno_gate_dryrun/plan.json` and stopped before clone or download. Checklist: `notebooks/kaggle_short_reno_gate/README.md`.
- Follow-on stub `src/equal_cat_blip_vqa_followon.py` wrote the 15×12 manifest seeds to `artifacts/equal_cat_blip_vqa_followon/plan.json`. BLIP weights are on disk (1,446,244,375 bytes) and were not loaded. Official `BLIP_vqa.py` still requires CUDA.

---

## 2026-12-01 ~14:34 secondary quota 0h, ReNO autopush armed, goal still open

- Goal unchanged: held-out Equal-cat BLIP-VQA random **0.6135**, teacher **0.7427**. No new VQA score. `clears_random_0_6135` false. `goal_complete` false. Nothing pushed.
- `short_tto_mps_v3` pid **3931** left running. Finished latent pairs: **0**. One partial. Log tail is prompt **1/12** `color_val:193` step **4/7** (IR 1.1008). Watcher **4029** and union waiter **34340** left running.
- Secondary `kaggle_as.sh secondary quota`: GPU **0.00h** remaining (used 35.48h / 30.00h), TPU 20.00h, refresh **2026-12-05**. Existing KGAT was accepted; no refresh. Username is `alinikkhahiyan`. The gate slug is `alinikkhah2001/...`, so no secondary copy was made. Record: `artifacts/kaggle_secondary_quota_2026-12-01.txt`.
- Primary re-poll by `src/push_reno_gate_when_quota.py` is still **0.00h** until 2026-12-05. Detached watcher pid **60764** sleeps 6h and pushes `notebooks/kaggle_short_reno_gate` only when primary GPU remaining is above 0. Status: `artifacts/push_reno_gate_when_quota/status.json`.
- Texture-resume mounts reconfirmed against `artifacts/dec5_kernel_push_ready_2026-12-01.json` (shard 0 and shard 1 `RESUME_MOUNT` strings match the notebooks and sit on that checklist beside the ReNO gate). They were not pushed.

---

## 2026-12-01 ~14:47 texture autopush armed, BLIP dry-run, goal still open

- Goal unchanged: held-out Equal-cat BLIP-VQA random **0.6135**, teacher **0.7427**. No new VQA score. `clears_random_0_6135` false. `goal_complete` false. Nothing pushed. Quota was not re-polled; both accounts remain **0.00h** GPU until 2026-12-05.
- `short_tto_mps_v3` pid **3931** left running. Finished latent pairs: **1** (`color_val:193`). Prompt **2/12** `color_val:281` has started. One partial. No images decoded. Watcher **4029** and union waiter **34340** left running.
- Gate autopush pid **60764** left sleeping. It was not restarted. Texture-resume sibling pid **86470** is sleeping and waiting for the gate push; it did not call Kaggle. Status: `artifacts/push_texture_resume_after_gate/status.json`.
- CPU BLIP dry-run passed: spaCy `en_core_web_sm` 3.8.0 loaded, checkpoint zip header matches, `torch.load` was not called, 0 images scored. Report: `artifacts/equal_cat_blip_vqa_followon/dry_run.json`. Post-gate CUDA command: `.venv-tto/bin/python src/equal_cat_blip_vqa_followon.py --print-score-command`.

---

## 2026-12-01 ~15:01 quota still 0, one v3 pair Read, gate inputs staged

- Goal unchanged: held-out Equal-cat BLIP-VQA random **0.6135**, teacher **0.7427**. No new VQA score. `clears_random_0_6135` false. `goal_complete` false. Nothing pushed.
- Live quota poll at 14:55: primary GPU **0.00h** (used 32.95h / 30.00h) and secondary GPU **0.00h** (used 35.48h / 30.00h), both refresh **2026-12-05**. TPU 20.00h on both. Watchers 3931, 4029, 34340, 60764, and 86470 were alive and were not restarted.
- `short_tto_mps_v3` still holds MPS. Finished pairs **1/12**. Prompt 2/12 `color_val:281` was at step 1/7 (IR 1.0722 → 0.9334). No decode and no union fit.
- Read `artifacts/short_tto_mps_v3/images/00_identity.png` and `00_best.png` (`color_val:193`, yellow leaf and green butterfly). Both put the yellow on the butterfly wing. There is no yellow leaf. ImageReward **0.5446 → 1.3754** did not fix the binding. Not a BLIP score.
- Staged, not measured: score schema `short-reno-gate-scores-v2` (`artifacts/kaggle_short_reno_gate_dryrun/scores_schema.json`, `measured_run=false`); 180-row seed grid (`artifacts/equal_cat_blip_vqa_followon/seed_grid.json`, `generate_now=false`, 0 Phase A seed overlaps); 15 diagnostic hard-binding rewrites (`artifacts/gate_hard_binding_prompts_2026-12-01/prompts.json`, free OpenRouter, **$0**, does not replace the gate prompts).

---

## 2026-12-01 ~15:15 quota still 0, failure labels and noun preflag

- Goal unchanged: held-out Equal-cat BLIP-VQA random **0.6135**, teacher **0.7427**. No new VQA score. `clears_random_0_6135` false. `goal_complete` false. Nothing pushed. No new Read.
- Live quota poll at 15:06: primary GPU **0.00h** (used 32.95h / 30.00h) and secondary GPU **0.00h** (used 35.48h / 30.00h), both refresh **2026-12-05**. TPU 20.00h on both. Watchers 3931, 4029, 34340, 60764, and 86470 were alive and were not restarted.
- `short_tto_mps_v3` still holds MPS. Finished pairs **1/12**. Prompt 2/12 `color_val:281` reached step 3/7 (IR 1.0722 → 1.0208). No decode.
- Free OpenRouter (`openrouter/free` → `particle-ai/particle-1:free`, spend **$0**) wrote 15 failure-mode labels and negative prompts to `artifacts/gate_binding_failure_labels_2026-12-01/labels.json`. `replaces_gate_prompts` false. The Kaggle notebook prompt text was not changed. Hard rows: bird `missing_bird` / `bear_only_render`; square tin `missing_square_tin` / `round_only_tin`; volcano `fused_single_peak`.
- `src/analyze_reno_gate_scores.py` is the post-download CPU screen for `scores.json`. Standing artifact `artifacts/gate_noun_preflag_2026-12-01/noun_preflags.json` has 15 images absent and `blip_allowed` false. On the already-Read v3 `color_val:193` pair, both frames flag `nested_color` (yellow inside green). That agrees with the earlier Read and is not a BLIP score. Eight CPU checks passed. The Dec 5 command is in `notebooks/kaggle_short_reno_gate/README.md`.

---

## 2026-12-01 ~15:25 joint screen on CPU, v2 preflag, volcano reread

- Goal unchanged: held-out Equal-cat BLIP-VQA random **0.6135**, teacher **0.7427**. No new VQA score. `clears_random_0_6135` false. `goal_complete` false. Nothing pushed.
- Live quota poll at 15:16: primary and secondary GPU **0.00h**, refresh **2026-12-05**, TPU **20.00h** each. Watchers 3931, 4029, 34340, 60764, and 86470 were alive. v3 finished pairs **1/12**. Prompt 2/12 `color_val:281` was at step 5/7 (IR 1.2802). No new PNG. No decode.
- TPU cannot run the gate: metadata is T4 with TPU off, and the loader, latent, and upstream adapter all require CUDA. No TPU kernel was pushed.
- `src/multireward_short_screen.py` ran the real joint `run_trajectory` (10 points, HPS 5 / IR 1 / CLIP 1 / PickScore 0.05) on manufactured CPU tensors. Joint best index **3**, ImageReward-only best index **0**. At the joint best, HPS **−1.846** and ImageReward **+2.403**. Not an image result and not a BLIP score. Artifact: `artifacts/multireward_short_screen/screen.json`.
- Pixel preflag on all eight v2 pairs: best-frame `likely_fail` on the tin (axis 0.423), the bird pair (blue inside brown 1.0), and `color_val:281` (yellow inside white). Those agree with the 14:08 Reads and were not reread.
- Reread `02_identity.png` and `02_best.png` (`shape_val:181`) because the preflag counted **4** skyline peaks and said `needs_read`. Both frames are a pyramid plus one snow mountain. The best cone is still that mountain. **No volcano.** A peak count is not a pass. Note added to `notebooks/kaggle_short_reno_gate/README.md`.

---

## 2026-12-01 ~15:35 v3 stoplight pair Read, joint selection locked

- Goal unchanged: held-out Equal-cat BLIP-VQA random **0.6135**, teacher **0.7427**. No new VQA score. `clears_random_0_6135` false. `goal_complete` false. Nothing pushed.
- Live quota poll at 15:28: primary and secondary GPU **0.00h**, refresh **2026-12-05**, TPU **20.00h** each. Watchers 3931, 4029, 34340, 60764, and 86470 were alive at 15:35. v3 finished pairs **2/12**. Prompt 3/12 `texture_val:132` was at step 0/7 (IR 1.7766) with only a partial latent, so it was not Read.
- Read `artifacts/short_tto_mps_v3/images/01_identity.png` and `01_best.png` (`color_val:281`, yellow stoplights on a snowy street). ImageReward **1.0722 → 1.5334**, best step 7. Both frames put the yellow on hanging lanterns, not on traffic signals. Binding fails. Not a BLIP score.
- The gate already selected `z_best` by `HPS*5 + ImageReward*1 + CLIP*1 + PickScore*0.05`. The dry-run now refuses an ImageReward-only index and writes `artifacts/kaggle_short_reno_gate_dryrun/selection_check.json`: joint index **3**, ImageReward-only index **0**, HPS **−1.846**, ImageReward **+2.403**. Manufactured tensors only. Seventeen tests passed.
- Free-LLM labels are post-hoc critique metadata in `artifacts/kaggle_short_reno_gate_dryrun/post_hoc_critique.json` (`replaces_gate_prompts` false, 15 official prompts unchanged, digest `1baef4609b6c…`).

---

## 2026-12-01 ~18:30 IR vs binding report (18 samples)

- **Detailed report:** `artifacts/reports/ir_vs_binding_findings_2026-12-01.md`
- **Packaged PNGs:** `artifacts/reports/samples/`
- **Documented samples:** 18 (v3: 6, v2: 8, smoke: 1, teacher identity对比: 3)
- **Pattern:** ImageReward rises on **all** logged v2/v3 partial cohorts while CompBench-style binding fails systematically (stoplight≠lantern, missing bird/tin/volcano/bottle, color-on-wrong-object).
- **Goal unchanged:** Equal-cat random **0.6135**, teacher **0.7427** — `goal_complete` **false**. No new BLIP-VQA.

| Run | Mean ΔIR | Binding (summary) |
|-----|----------|-------------------|
| v2 (8) | **+0.908** | 1/8 clear split (wallet/window); gate nouns fail |
| v3 (6 saved) | **+0.315** | leaf/butterfly, stoplights, book/vase, tire w/o bottle fail |
| amortize v2 holdout | val MSE **−10.1%** | IR-TTO targets do not transfer |

## 2026-12-01 ~18:32 inspect turn (7/12 v3, Dec5 hardening)

- Goal unchanged: Equal-cat random **0.6135**, teacher **0.7427** — `clears_random_0_6135` **false**. No new BLIP-VQA. No Equal-cat improvement claimed.
- v3 **7/12** finished latents (`00`–`06`); prompt **8/12** `color_val:136` at step **1/7** (IR **−2.18**). `07_latents.partial.pt` only — no Read this turn.
- GPU primary + secondary **0.00h** until **2026-12-05**; gate kernel not pushed; autopush **60764** alive.
- Dec5 readiness re-verified: gate dry-run, BLIP follow-on dry-run (`dry_run_ok`), warmstart CPU tests **9 passed**; joint selection still rejects IR-only best (prior `selection_check.json`).
- Latent/2h event waits re-armed in-agent but **did not persist** after shell exit — parent should poll `07_latents.pt` or start `artifacts/short_tto_mps_v3/wait_for_07_latents.sh` from a durable session.
- **Fix (~18:35):** `nohup`/`setsid` from agent shell still dies on teardown; **Python `subprocess.Popen(..., start_new_session=True)`** re-arms waiter + 2h heartbeat with **PPID=1**. Pid files: `wait_for_07_latents.pid`, `riml_goal_2h_heartbeat.pid`. Wake log: `artifacts/short_tto_mps_v3/latent_poll_wake.log`.

## 2026-12-01 ~18:45 Dec5 analyze hardening (joint vs IR-only)

- Goal unchanged: Equal-cat random **0.6135** — `clears_random_0_6135` **false**. No BLIP-VQA this turn.
- `src/analyze_reno_gate_scores.py`: per-row `joint_best_idx` / `ir_best_idx` audit; flags `ir_only_index_differs_joint_saved` and `noun_gate_rejects_ir_only_winner` on required prompts; blocks BLIP when `best_index ≠ joint_best_idx` (`kernel_saved_non_joint_latent`).
- `artifacts/gate_dec5_acceptance_checklist.md` + link from `notebooks/kaggle_short_reno_gate/README.md` (v3 IR↑/mouse/stoplight/tin/bird failures as explicit reject rules).
- **20** CPU tests passed (`test_analyze_reno_gate_scores`, `test_short_reno_gate_selection`). Waits **60671**/**60672** confirmed alive. `07_latents.pt` still absent. GPU **0.00h** until Dec 5 — gate not pushed.

## 2026-12-01 ~18:50 teacher-joint M1 partial fit (not BLIP)

- Goal unchanged: Equal-cat random **0.6135** — `clears_random_0_6135` **false**. **No** Equal-cat BLIP score. **No** Read 07 (`07_latents.pt` absent; v3 **8/12** `color_val:136` step **2/7**).
- Waits **60671** / **60672** alive. GPU **0.00h** until Dec 5 — `kaggle_short_reno_gate` **not** pushed. v3 **3931** unchanged (no second SD-Turbo).
- **Teacher inventory:** joint ReNO partial export **720/151** pairs (`mapper_export_expscale_partial_v1`); landed shards **426+445** records. IR-only `amortize_tto_v3` holdout still **≤ identity** (abandoned for promotion).
- **M1 on joint teachers (MPS, 12 epochs):** identity val MSE **0.041105**; best **M1-w16** val **0.040941** (**+0.40%** vs identity); **M1-w32** **0.040995** (**+0.27%**). Artifact: `artifacts/teacher_joint_m1_partial_2026-12-01/summary.json`. Latent MSE only — same ~0.3% plateau as reward-tilt FiLM probes.
- **Next:** Read **07** when latents land; Dec 5 GPU gate + BLIP; mapper needs beyond-marginal latent fit for gate-facing eval.

## 2026-12-01 ~19:20 teacher-joint M1 decode + stronger depth probe

- Goal unchanged: Equal-cat random **0.6135** — `clears_random_0_6135` **false**. **No** Equal-cat BLIP. **No** Read **07** (`07_latents.pt` absent; v3 **dead** at **7/12**, `07_latents.partial.pt` only; prompt **8/12** `color_val:136` crashed mid-step — **not** restarted this turn).
- Waits re-armed detach: `wait_for_07_latents.sh` **76308**, `riml_goal_2h_heartbeat.sh` **76309** (+ legacy **60672** still alive). GPU **0.00h** until Dec 5 — gate **not** pushed (**60764** alive).
- **Decode (CPU):** `src/decode_teacher_joint_m1_partial.py` → `artifacts/teacher_joint_m1_partial_2026-12-01/decode/` — four **prompt-disjoint** partial-export val pairs (`color_val:205` bird/canary, `color_val:21` elephant/suitcase, `color_val:146` bus/tree, `color_val:149` dove/feather). **Read:** z0 vs **M1-w16** vs teacher z* panels are **near-copies**; bird/canary and bus/tree show **color/bind leaks** on z0/M1 that teacher z* sometimes fixes — M1 does **not** close the teacher binding gap visually.
- **Stronger M1 (MPS, 12 ep):** `m1_d2_w64_zinit` best val **0.040972** (**+0.32%** vs identity **0.041105**); `m1_d3_w64_zinit` **0.041012** (**+0.23%**). `artifacts/teacher_joint_m1_partial_2026-12-01/stronger_probe_summary.json` — **not_a_promotion**.
- **Next blocker:** resume v3 for **07** bird/bear Read; **Dec 5** joint gate + official BLIP as decisive mapper gate; latent MSE plateau on joint teachers.

## 2026-12-01 ~19:30 M2 CVAE joint partial (CPU smoke)

- Goal unchanged: Equal-cat random **0.6135** — `clears_random_0_6135` **false**. No BLIP. **No** Read **07** (`07_latents.pt` absent; v3 resume **1854** on **8/12** `color_val:136` step **0/7**).
- Duplicate heartbeat **60672** stopped; **76309** remains. GPU quota not re-polled (CLI path missing this turn); treat as **0.00h** until **Dec 5**.
- **M1 recap (joint 720/151):** decode Read shows **M1≈identity** while teacher z* binds better; depth/width probes **+0.23–0.32%** val latent MSE only (`stronger_probe_summary.json`). IR-TTO amortize abandoned.
- **M2 entry:** `src/teacher_joint_m2_partial_train.py` (production `LatentMapper` M2: encoder on `(z,Δ)`, posterior KL, decoder FiLM on `(z, text∥u)`). Dec5 notebook builder: `src/build_teacher_joint_m2_kaggle.py` → `notebooks/kaggle_teacher_joint_m2_partial_dec5/` (slug `teacher-joint-m2-partial-dec5-v1`, unpushed).
- **CPU smoke (`--smoke`, 256 train / full 151 val, 4 ep):** identity val **0.041105**; best **M2-w32-ld16-zinit** **0.041032** (**+0.18%**); **M2-w32-β0.01** **0.041026** (**+0.19%**). KL ≪1 after warmup (`smoke_summary.json`). **Not** promotion; same plateau band as M1.
- **Pivot rationale:** deterministic residual M1 cannot absorb multi-modal `(z,text)→z*` across prompts; M2 adds low-dim stochastic `u` at decode but smoke still collapses toward identity in latent MSE — need longer GPU fit + decode/BLIP, not more M1 width.
- **Dec 5 plan:** after gate quota, push partial-export dataset + M2 notebook (60 ep, w128); decode best M2 vs M1 vs z* on disjoint val; official Equal-cat BLIP remains promotion gate.

## 2026-12-01 ~20:10 joint-partial residual diagnosis + Δ-weight probe

- Goal unchanged: Equal-cat random **0.6135** — `clears_random_0_6135` **false**. No BLIP. **No** Read **07** (`07_latents.pt` absent; v3 **1854** on **8/12** `color_val:136` step **2/7**; MPS held).
- GPU **0.00h** until Dec 5 — gate **not** pushed.
- **Residuals (871-row joint partial export):** val mean ‖Δ‖₂ **25.68**; cos(z₀,z*) **0.980**; Δ explains **~4%** latent variance; within-prompt Δ cosine **~0.01** → multi-modal corrections, not a single regressable direction. JSON: `artifacts/teacher_residual_stats_2026-12-01/residual_stats.json` (`src/analyze_teacher_residual_stats.py`).
- **Fix tried:** ‖Δ‖²-weighted normalized-Δ MSE, zero-init M1 w64 d2, CPU 16 ep → val MSE **0.041004** vs identity **0.041105** (**+0.25%** only). `artifacts/teacher_joint_m1_delta_weight_2026-12-01/summary.json`. Plateau persists.
- **Kaggle dataset:** staged `artifacts/kaggle_mapper_partial_dataset_stage/` for `alinikkhah2001/mapper-expscale-partial-v1`; version upload via `kaggle_as.sh` **in flight** (see `artifacts/kaggle_mapper_partial_dataset_upload_2026-12-01/status.json`).
- **Next:** land **07** latents/PNGs + Read; finish dataset upload; Dec 5 gate BLIP then M2 partial GPU — not more M1 reweighting without new evidence.

## 2026-12-02 03:11 — Bottleneck MLP train/eval decode report

- Full report: `artifacts/reports/bottleneck_mlp_train_val_2026-12-01/REPORT.md`
- Curves: `training_curves.png` | Samples: `samples/{train,eval}_*_grid.png` (3+3)
- Train MSE **0.042→0.015** (~**+64%** vs identity); val best ep1 **0.04115** vs id **0.04111** (never improves; longer train hurts val)
- No sealed test in partial export — eval = validation 151
- Not Equal-cat BLIP; goal still open vs 0.6135
## Enhancement campaign 2026-12-02

- Hypotheses + BoN IR vs noun-min CLIP: `artifacts/reports/enhancement_campaign_2026-12-02/REPORT.md`
- **Clear feat:** bird/bear — BoN-nounMin shows large brown bird; BoN-IR shows two bears (IR 1.43) — binding anti-correlated with IR
- Metrics: IR pick always ↑ IR (mean Δ+0.66); noun-min always ↑ slightly (mean Δ+0.025); Equal-cat still unmet

## 2026-12-02 — Gate-noun noun-min BoN N=8

- `artifacts/reports/noun_min_bon_gate_nouns_2026-12-02/REPORT.md`
- All 3 required nouns: noun-min ↑ (mean Δ **+0.047**); Reads show bird recovery, clearer tin, more conical volcano vs identity
- Equal-cat still open; GPU 0 until Dec 5

## 2026-12-02 — noun-min BoN all 15 gate prompts

- Merged: `artifacts/reports/noun_min_bon_gate15_merged_2026-12-02/` — **15/15** noun-min ↑ vs identity, mean Δ **+0.032**
- Not Equal-cat; GPU 0 until Dec 5

## 2026-12-02 — noun-min BoN clear feat + local BLIP probe

- Merged gate15 noun-min: 15/15↑, mean Δ **+0.0318**
- Hard N=16: 5/5↑, mean Δ **+0.050** (bird +0.081, wallet +0.096)
- Local BLIP slot product: 5/5 wins, mean Δ **+0.308** (not Equal-cat)
- Dec5 multi-seed plan + helpers landed; GPU 0h until Dec 5

## 2026-12-02 — BLIP-rerank BoN bird/bear

- BLIP product **0.868** vs id ~0 (Δ+0.868); blue bear yes **0.913** vs 0.004
- Gallery: `artifacts/reports/clear_feat_gallery_2026-12-02/`
- Equal-cat still open; GPU 0 until Dec 5

