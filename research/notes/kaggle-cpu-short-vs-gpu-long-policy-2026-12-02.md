# Kaggle submission policy: CPU-short proofs vs GPU-long queue jobs

**Lesson (2026-12-02):** Deep T4 queues (interactive position **1377**) make tiny GPU smokes a waste. Prove methods on **CPU/short** runs; put only **long, self-contained, resumable ≥10h** notebooks into the GPU queue.

## Two lanes

| Lane | Accelerator | Purpose | Wall | Must include |
|------|-------------|---------|------|----------------|
| **A. Proof** | **CPU** (or local MPS) | Validate method, see numbers/plots fast, iterate research | minutes–≤1h | Small notebook or local script; honest “not Equal-cat / not GPU evidence” labels |
| **B. Production queue** | **GPU T4 x2** | Burn scarce queue+quota on real work | **≥10h** (session often caps ~12h) | Self-contained `.ipynb` only; checkpoints; samples; plots; learning curves; REPORT; resume-from-dataset; backups if mid-fail / quota cut |

**Do not** submit 1-cell GPU smokes into a deep queue except as a one-time scheduler probe. After phone-verify + capacity are known, **every GPU queue slot** should be a Lane-B notebook.

## Queue wait estimation (measured online, Nov–Dec 2026)

Kaggle does **not** publish ETA. Empiricial anchors:

| Source | Position | Observed drain | Rough ETA |
|--------|----------|----------------|-----------|
| [ruocco.it](https://ruocco.it/news/free-32gb-vram-kaggle-vs-rtx-3060/) | 19 | ~3 min to start | light load |
| [note.com measurement](https://note.com/ai_jikken_lob/n/n399f4ecfb3b4) night | 1054 → 984 in ~30 min | ~2.3 positions/min | **pos/2.3 min** |
| Same, morning | 586 → 162 in 45 min | ~9.4 positions/min | **pos/9.4 min** |
| Forum bugs | any | 5–42h+ never start | treat as orphan; cancel only if version shows stuck “Starting” with no Active Event |

**Our case (pos 1377):**
- Optimistic morning-like drain: \(1377 / 9.4 \approx 146\) min ≈ **2.5 h**
- Pessimistic night-like drain: \(1377 / 2.3 \approx 600\) min ≈ **10 h**
- Plus **≥10 h** run once live → plan **~12–20 h** wall-clock calendar time; weekly quota is **30 h** of *running* GPU (queue time does not consume quota).

**Rule:** `expected_value ≈ P(start) × useful_GPU_hours`. Deep queue ⇒ maximize useful hours (≥10) and resumeability.

## Lane-B notebook checklist (fail the push if missing)

1. **Self-contained:** all `.py` embedded or mounted; push = `.ipynb` only.
2. **Proven:** method already shown on Lane-A (CPU/local) with inspected samples / metrics logged.
3. **Wall ≥10h** with `RIML_WALL_HOURS` (or equivalent) and early checkpointing.
4. **Resume:** `checkpoints/status.json` (+ latents/images); mount prior dataset on next version.
5. **Artifacts every N steps / round:** samples PNG, side-by-side grids, reward/loss curves, `REPORT.md`, `progress.jsonl`.
6. **Readable narrative:** `#` / `##` / `###` hierarchy, executive summary, config table, how to resume, Equal-cat honesty.
7. **Public or owner-inspectable** when we need cross-login visibility.
8. **One GPU job per account** while queued (batch cap ≈2; don’t stack competing smokes).

## Lane-A checklist

- CPU kernel or local `.venv-tto` / MPS.
- Short wall; no dependence on T4 queue.
- Outputs under `artifacts/reports/…` with `not_equal_cat_blip: true` until official scorer.
- Used to green-light what goes into Lane-B.

## This project mapping

| Work | Lane |
|------|------|
| BLIP-rr / decomp / N=32 / clear-feat Reads | **A** (local) |
| `gpu-queue-smoke-v1` | probe only; **not** for deep-queue residency |
| `riml-clear-feat-longrun-10h-v1` | **B** primary while Equal-cat path needs trajectories |
| Self-contained `reno-short-multireward-gate-v1` alone (~0.5h) | too short for deep queue — fold into 10h longrun or extend wall with extra seeds/rounds |
| `reno-equal-cat-180-v1` (~4h) | only after noun Read; prefer stretch to 10h with BLIP stage + extras or run after longrun checkpoints exist |
| Primary Dec-5 gate when quota refreshes | **B** if queue deep; else gate then equal-cat per scarce plan |

## Ops when already sitting at position 1377

1. **Do not cancel** just to swap notebooks (resets to the back).
2. When the session **starts**: immediately Run All / paste the **Lane-B longrun** (or Save Version of longrun), not another smoke.
3. Version checkpoints as a **dataset** before the session dies.
4. Next batch push from CLI: longrun folders (`notebooks/kaggle_clear_feat_longrun*`), not smoke.

## Related files

- Diagnosis: `research/notes/kaggle-gpu-queue-diagnosis-2026-12-02.md`
- Scarce Equal-cat order: `research/notes/equal_cat_scarce_gpu_plan_2026-12-02.md` (amend: deep queue ⇒ prefer ≥10h combined job)
- Longrun: `notebooks/kaggle_clear_feat_longrun/`
- Self-contained gate packs: `research/notes/kaggle-selfcontained-gate-equalcat-2026-12-02.md`
