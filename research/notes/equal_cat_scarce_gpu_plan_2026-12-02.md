# Equal-cat progression under scarce GPU (2026-12-02)

**Goal (unchanged):** sealed Equal-cat Disentangled BLIP-VQA mean **> 0.6135** (campaign bar often **≥ 0.6435**); teacher reference **0.7427**.  
**Baseline:** random **0.6135**; M1 **0.5890**; M2 **0.5881** (`artifacts/kaggle_vqa_v9_primary/vqa_summary.json`).

**Not evidence for Equal-cat:** local BLIP slot-product rerank (gate-15 N=32 mean Δ **+0.360**, `artifacts/reports/n32_amplify_campaign_2026-12-02/summary.json`); clear-feat Reads (`artifacts/reports/clear_feat_validated_read_2026-12-02/summary.json` sets `not_equal_cat_blip: true`, `clears_random_0_6135: false`).

**Quota state:** primary/secondary GPU **0.00h** until **2026-12-05**; meysam/cyrus **30.00h**, phone-verified, interactive Edit showed queue position **1377** (platform T4 volume — see `research/notes/kaggle-gpu-queue-diagnosis-2026-12-02.md`). **Stay in that queue**; do not thrash resubmits. **One active GPU session per account** (batch cap ≈ 2).

---

## 1. First T4 session on meysam or cyrus (strict order)

| Step | Action | GPU budget (opt only) | Stop if |
|------|--------|----------------------|---------|
| **0** | `kaggle_as.sh tertiary\|quaternary quota`; cancel other **QUEUED/RUNNING** GPU on that account; confirm **one** kernel slot free. | 0 | Two GPU jobs on same account. |
| **1** | **Deep queue (≥~100 positions):** do **not** spend the slot on smoke. When interactive/batch starts, run **Lane-B** `notebooks/kaggle_clear_feat_longrun` (**≥10h**, checkpoints, plots, REPORT) which already embeds joint clear-feat + multiseed. Short gate alone is only for *shallow* queues. | **≥10h** | — |
| **2** | If queue is shallow / session already warm with &lt;2h left: push/run self-contained **`reno-short-multireward-gate-v1`** (`RIML_GATE_MULTISEED_K=4`). Joint 50 pt / 49 updates; saved frame = **joint** argmin. Prefer folding this into the 10h longrun when wait was costly. | **~0.30–0.55h** | `load_failed`, `cuda_failed` with empty `images/`. |
| **3** | Download `short_reno_gate/` immediately (partial OK). **Do not** start equal-cat 180 or 10h clear-feat longrun in parallel on same account. | 0 | — |
| **4** | **CPU only:** `src/analyze_reno_gate_scores.py` → preflag; `src/gate_post_joint_rerank.py` (BLIP slot-product on `multiseed_candidates.json` for the three `REQUIRED_NOUN_IDS`). | 0 | `blip_allowed` false with missing PNGs. |
| **5** | **Human Read** bird / square tin / volcano (mandatory table in `artifacts/gate_dec5_acceptance_checklist.md`). Volcano: reject twin pyramids / fused peaks (N=32 still fail-closed Read). | 0 | **Any** of three fails → **no** Phase B; optional offline aug-prompt volcano only. |
| **6** | **Only if step 5 passes:** write `notebooks/kaggle_equal_cat_180/noun_gate_pass.json` (signed Read sidecar path recorded in plan). Push **one** `kaggle_equal_cat_180` session. Same 50-pt joint recipe, 12 manifest seeds × 15 prompts. | **~3.6–4.0h** p50–p90 | 9h wall → partial download + resume policy in kernel README. |
| **7** | After 180 PNGs land: `equal_cat_180_entry.py --stage-blip` on download tree; run printed **`src/equal_cat_blip_vqa_followon.py --print-score-command`** on **CUDA in same or next** session (BLIP checkpoint ~1.4GB; scorer refuses MPS). | BLIP: plan for **+0.5–1.5h** wall (profile first 10 images) | Mean ≤ 0.6135 → goal stays open; log honestly. |
| **8** | **Defer** texture resume shards and **defer/cancel** redundant `riml-clear-feat-longrun-10h` if step 2–7 consumed the weekly budget for that account. Texture resume is **teacher dataset**, not Equal-cat gate. | ~0.5h+ each | Equal-cat not yet attempted. |

**Do not run on scarce quota:** IR-only `reno-short-tto-priority-v1`; full 10h clear-feat longrun **before** gate+noun pass unless longrun already holds unique checkpoints worth merging into step 4.

**Account pick:** whichever of meysam/cyrus exits QUEUED first; keep the other idle for step 7 BLIP-only rerun if step 6 hits wall clock.

---

## 2. Joint 50-pt ReNO + BLIP clear-feat (quota-efficient coupling)

**Principle:** GPU time buys **trajectories**; BLIP clear-feat **selection** is mostly **post-download on laptop** (`gate_post_joint_rerank.py`, `blip_decomp_rerank_existing.py`). Do not pay T4 hours to run slot-product BLIP inside Kaggle unless a kernel has zero local sync path.

| Layer | Where | What |
|-------|--------|------|
| **A. Joint optimize** | T4 kernel | 50-point four-reward SGD; save all trajectory frames or multiseed finals per plan. |
| **B. Candidate pool** | T4 optional | `RIML_GATE_MULTISEED_K=4` **only** on `color_val:136`, `shape_val:83`, `shape_val:181` (~12 trajectories / ~0.24h incremental). Skip multiseed on flat gate rows (leaf/butterfly Δ **−0.01**, bracelet/jacket **+0.006** per N=32). |
| **C. BLIP pick** | Local CPU/MPS | Among each prompt’s pool, select **BLIP slot-product** argmax (not IR argmin). Offline recipe validated: bird **+0.868**, tin **+0.507**, tire/bottle **+0.599** Δ — still **not** Equal-cat. |
| **D. Read gate** | Human | BLIP↑ without noun pixels fails (cricket **+0.755** Δ but fail-closed Read; wallet BLIP↑, separate window fail-closed). |
| **E. Official score** | CUDA only | Category means from adapter layout `color|shape|texture-reno_joint_50` after **full 180** generation. |

**Waste avoiders**

- One kernel per account; no duplicate gate pushes.
- Do not re-run N=32 local BoN on prompts already covered unless testing a **new** aug-prompt (volcano: aug helped sep **0.500→0.695** Read; container/jar aug **fail-closed**).
- If clear-feat longrun (meysam/cyrus) completes while gate runs elsewhere, **merge** its `ms_*` / checkpoint latents into step 4 **instead of** a second 10h run.
- Primary Dec-5 autopush (`com.riml.push-reno-gate`) remains for **alinikkhah2001**; do not double-push same gate on primary + tertiary same day without checking `artifacts/push_reno_gate_when_quota/status.json`.

---

## 3. Local MPS BoN latents → smaller Equal-cat probe (honest limits)

**What local MPS can do**

- Expand candidate pools (N=8→32) and export **PNG + `z_best` latents** for gate prompts and for offline “clear-feat” winners (bird/tin/tire_bottle Reads in `clear_feat_validated_read_2026-12-02`).
- Pre-rank which **noise seeds** to spend GPU on using BLIP slot-product (same proxy as N=32 campaign).
- CPU dry-runs: `equal_cat_blip_vqa_followon.py --dry-run`, layout tests (`artifacts/kaggle_equal_cat_180_dryrun/`).

**What local cannot do**

- **Official Disentangled BLIP-VQA** scoring (`BLIP_vqa.py` path expects **CUDA**; `ran_vqa: false` until GPU scorer runs).
- **Warm-start joint gate** from local BoN latents for bird/tin/volcano: `export_gate_teacher_warmstart.py` map has **no** entries for those three IDs (only overlap prompts like `color_val:281`).
- Claim **any** number comparable to **0.6135** from slot-product Δ, CLIP noun-min, or IR.

**Permitted “probe” (diagnostic only, label clearly)**

| Probe | Size | Purpose | Promotion rule |
|-------|------|---------|----------------|
| **Gate-15 single-seed Equal-cat-style** | 15 images, 1 seed each | Sanity after joint+BLIP pick vs identity | **Cannot** clear 0.6135; not the sealed 12-seed protocol. |
| **Noun-tier CUDA mini** | 3 prompts × 12 seeds = **36** images, official scorer | Cost ~**0.7–0.9h** opt + BLIP if gate passes but 4h grid risky | May **inform** go/no-go; **not** a substitute for 180 mean unless pre-registered and still followed by full grid. |
| **Category slice** | 60 images (one category) | Debug shape vs color failure modes | Report as exploratory; do not merge into headline mean without full 180. |

**Recommendation:** use MPS BoN to **fix noun gate assets** and to choose multiseed offsets; spend the **first** scarce T4 tranche on step 2→6 above, not on a parallel local-decoded “fake Equal-cat.”

---

## 4. Fail-closed vs promoting clear-feat / BLIP-rerank

| Claim | Required evidence | Auto-reject |
|-------|-------------------|-------------|
| Beats random **0.6135** | `vqa_summary.json` (or follow-on equivalent) with **mean of color/shape/texture means** > 0.6135 on **official** adapter, matched 120-val prompts, 12 seeds where protocol says 12 | Slot-product Δ, IR↑, CLIP noun-min, `phase_a_passed`, kernel flags, `clears_random_*` in sidecars without scorer run |
| Clear-feat / BLIP-rr “works” | Read-inspected binding + **optional** category slice BLIP on CUDA | `clear_feat_validated_read` alone; tire/bottle/bird grids without Equal-cat |
| Noun gate pass | All three Read passes + `noun_gate_pass.json` | Volcano pyramids; wallet fused window; cricket blob; container/jar glass-only aug |
| Phase B authorized | Step 5 pass + digest match `GATE_DIGEST` | Reward delta only; `joint_best_idx == ir_best_idx` on IR-failure prompts without Read |
| Teacher recovery % | Predeclared teacher gain gate | Ad-hoc Recovery% from 15 images |

**Promotion ladder**

1. **Diagnostic:** N=32 / clear-feat (current state) — keep in `artifacts/reports/*`, README “Latest improvement research,” **not** abstract conclusion.
2. **Binding gate:** joint 50-pt + multiseed + local BLIP pick + Read → unlock `equal_cat_180`.
3. **Primary metric:** full **180** CUDA BLIP → compare to **0.6135** / **0.6435** bar.
4. **Optional success:** Read gallery on ≥12 matched prompt/seed pairs showing binding wins **and** metric step 3.

Until step 3 completes, state: *“Equal-cat blocked; offline BLIP-rerank mean Δ +0.36 is not Equal-cat.”*

---

## Resource snapshot (assumptions)

| Work unit | VRAM | GPU-h (opt) | Notes |
|-----------|------|-------------|--------|
| Gate 15 + K=4 multiseed | ≤14 GB T4 | 0.30–0.55 | Median joint step ~72s/prompt from landed teachers |
| Equal-cat 180 grid | ≤14 GB T4 | 3.6–4.0 | Same recipe; 9h session ceiling |
| BLIP score 180 | CUDA | TBD; smoke 10 imgs first | Checkpoint pinned under `data/external/blip/` |
| Local N=32 BoN / rerank | MPS unified memory | 0 GPU-h | Do not load second SD-Turbo while `short_tto_mps_v3` active |

**Go/no-go to scale (next week):** (1) gate download complete; (2) three-noun Read pass; (3) equal-cat mean **> 0.6135** on first full or preregistered mini+full protocol; else iterate **selection** (multiseed + BLIP pick + volcano aug), not M1/M2 latent MSE.

**Logging:** append measured outcomes to `research/notes/durable-results-log-2026-12-01.md` and `artifacts/IMPROVEMENT_LOG.md` with `not_equal_cat_blip: true` until step 3 JSON exists.