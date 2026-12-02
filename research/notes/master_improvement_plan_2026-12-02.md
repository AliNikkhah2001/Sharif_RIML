# Master improvement plan — Sharif RIML noise mapper / Equal-cat

**Written:** 2026-12-02  
**Goal (success gate):** sealed Equal-cat Disentangled BLIP-VQA mean **> 0.6135** (campaign bar **≥ 0.6435**) **and** agent-Read validated binding samples. Teacher reference **0.7427**. M1/M2 still below random (**0.5890 / 0.5881**).

**Hardware reality:** Kaggle free GPU = T4 x2, ~**30 h/week**, session ≤**12 h**, phone-verified. Interactive queue measured at position **1377** (~**2.5–10 h** wait). Primary/secondary GPU **0.00 h** until **2026-12-05**. meysam/cyrus **30 h** each, phone-verified.

**Lanes:**  
- **research** = design, critique, logging, reports (no heavy compute claim)  
- **cpu** = local MPS/CPU or Kaggle CPU kernels (short proofs)  
- **gpu** = Kaggle T4 Lane-B (≥10 h preferred when queue deep)

**Blocker legend:**  
- **HARD** = goal cannot advance on the main Equal-cat path until done  
- **SOFT** = slows learning / wastes quota / hurts hygiene, but parallel work continues  
- **NONE** = optional / parallel / deferred

Times are **person-hours of agent+human work** or **GPU-hours of run wall** as marked. Calendar wait for queues is separate.

---

## 0. North-star dependency graph

```mermaid
flowchart TD
  A[Lane A CPU proofs<br/>BLIP-rr / decomp / N=32] --> B[Lane B ≥10h GPU longrun<br/>joint ReNO + checkpoints]
  B --> C[Download + local BLIP pick]
  C --> D[Noun Read bird/tin/volcano]
  D -->|pass| E[equal-cat 180 GPU]
  D -->|fail| A2[CPU aug-prompt / more seeds]
  E --> F[CUDA official BLIP-VQA]
  F -->|mean > 0.6135| G[Goal: validated samples + beat random]
  F -->|fail| H[Iterate selection / rewards / prompts]
  Q[T4 queue depth] -.->|HARD until live| B
  P[Primary GPU 0 until Dec-5] -.->|SOFT parallel| B
```

---

## 1. Ideas inventory (everything on the table)

### 1.1 Settled / do not revive as mainline
| Idea | Status | Why |
|------|--------|-----|
| Latent-MSE / HyperNoise / bottleneck-MLP → z* | Falsified | ≈ identity; val no transfer |
| ImageReward-only TTO as CompBench path | Falsified | IR↑, binding fails |
| Amortize IR-TTO targets | Falsified | Holdout MSE worse than identity |
| M2 K=8 MSE oracle | Falsified | +0.23% vs identity |
| Promote BLIP-rr Δ as Equal-cat | Forbidden | Different metric; `not_equal_cat_blip` |
| Tiny GPU smoke as deep-queue resident | Forbidden policy | Wastes 1377-deep waits |

### 1.2 Active / promising
| Idea | Lane | Note |
|------|------|------|
| Joint 50-pt four-reward ReNO (HPS5+IR1+CLIP1+PS0.05) | gpu | Teacher semantics; Phase A |
| Multiseed K=4 on bird/tin/volcano only | gpu+cpu | Cheap diversity on hard nouns |
| BLIP slot-product / attr-decompose selection | cpu | Local after GPU trajectories |
| Clear-feat Reads (bird, tin, tire/bottle) | research+cpu | Diagnostic wins; not Equal-cat |
| Aug-prompt BoN (volcano helped sep; cricket/container fail-closed) | cpu | Selective only |
| ≥10h self-contained longrun + ckpt dataset | gpu | Lane-B policy |
| Equal-cat 180 + CUDA BLIP follow-on | gpu | Only after noun Read |
| Texture teacher resume (29 pairs) | gpu | Dataset completeness; not Equal-cat score |
| Dec-5 primary autopush gate | gpu | When quota >0 |
| LLM-API synthetic hard prompts | research+cpu | Optional stress set; label synthetic |

### 1.3 Medium / long-term research ideas
| Idea | Horizon | Risk |
|------|---------|------|
| Reward-tilt / sequential vs joint schedule for binding | mid | May need new GPU teacher shards |
| Mapper that predicts **Δz selected by BLIP** not MSE-to-z* | mid–long | Needs selected targets from longrun |
| Best-of-N at inference (no mapper) as strong baseline | short–mid | Already partly measured; seal Equal-cat still needs 180 |
| Two-T4 data parallel / batch=2 if VRAM allows | mid | Code change; 2× cards are separate 16GB |
| Colab / other GPU as overflow | mid | Ops overhead; keep provenance |
| Official CompBench full Color/Shape/Texture grids beyond gate-15 | long | Large GPU |
| Report Section 8 open paths + five LaTeX variants sync | ongoing | Truthful claims only |
| Multi-account queue lottery (meysam ∥ cyrus) | short | Cap 2 sessions/account; one Lane-B each |
| Interactive UI wait + batch longrun on second account | short | Don’t double-queue same account |

---

## 2. Task & subtask list

Format: `ID | tags | blocker | time | task`

### A. Ops / queue (now)

| ID | Tags | Blocker | Time | Task / subtasks |
|----|------|---------|------|-----------------|
| A1 | gpu, research | **HARD** (for fresh-account GPU path) | Calendar **2.5–10 h** wait | Stay in interactive queue (pos 1377); do not cancel/resubmit |
| A1.1 | research | NONE | 5 min | Note current position periodically in durable log |
| A2 | gpu | **HARD** (once live) | 15–30 min setup | When session starts: Run All **Lane-B** `kaggle_clear_feat_longrun` (not smoke) |
| A2.1 | gpu | HARD | **10–12 GPU-h** | Complete ≥10h wall with rounds + checkpoints |
| A2.2 | gpu | HARD | 20–40 min | Version output as dataset `riml-clear-feat-ckpt-v1` before session death |
| A3 | gpu | SOFT | 0 until COMPLETE | Watcher `push_gate_when_fresh_gpu_unstuck` pushes longrun after smoke COMPLETE (backup path) |
| A4 | gpu | SOFT | 5 min | Keep **one** GPU job per account; cancel zombie smokes after longrun is resident |
| A5 | gpu | SOFT until Dec-5 | 0 now | Primary/secondary quota refresh **2026-12-05**; autopush gate |
| A6 | cpu | NONE | 10–20 min | CPU smoke kernels only for API/auth proofs (already done on cyrus) |
| A7 | research | NONE | 30–60 min | Refresh queue ETA if position changes (drain rate log) |

### B. Lane-A CPU / local proofs (parallel while queued)

| ID | Tags | Blocker | Time | Task / subtasks |
|----|------|---------|------|-----------------|
| B1 | cpu | NONE | 1–3 h | Finish cricket + volcano **decomp** driver; write `summary.json` |
| B1.1 | research | NONE | 20–40 min | Agent Read top decomp frames; fail-closed if no cricket/volcano |
| B2 | cpu | NONE | 2–6 h | Continue N=32 / aug-prompt only on **flat or fail** prompts (bracelet, leaf, container, cricket) |
| B3 | cpu | NONE | 1–2 h | Pack clear-feat gallery + fail gallery; update `clear_feat_validated_read` |
| B4 | cpu | NONE | 2–4 h | `gate_post_joint_rerank` dry path on any downloaded partials |
| B5 | cpu, research | NONE | 1–2 h | LLM-API synthetic hard-binding prompts (optional); generate small set; **do not** claim Equal-cat |
| B6 | cpu | NONE | 30–60 min | Local integrity: `pytest tests/test_kaggle_selfcontained_gate_equalcat.py` before each Lane-B push |
| B7 | research | NONE | 1 h | Append all Reads/metrics to durable log + IMPROVEMENT_LOG with honesty flags |

### C. After first Lane-B download (Equal-cat critical path)

| ID | Tags | Blocker | Time | Task / subtasks |
|----|------|---------|------|-----------------|
| C1 | cpu | **HARD** | 30–90 min | Download longrun/gate outputs; verify images + `scores` / latents |
| C2 | cpu | **HARD** | 1–3 h | Local BLIP slot-product / decomp pick on bird/tin/volcano pools |
| C3 | research | **HARD** | 30–60 min | **Noun Read** checklist (`gate_dec5_acceptance_checklist.md`) |
| C3.1 | research | HARD | — | Pass all three → write `noun_gate_pass.json` |
| C3.2 | research, cpu | HARD if fail | 2–8 h | Fail → CPU aug-prompt / more seeds; **no** equal-cat push |
| C4 | gpu | **HARD** (after C3.1) | **3.6–4 GPU-h** (+ queue) | Push self-contained `reno-equal-cat-180-v1` (prefer stretch toward 10h with extras if queue deep) |
| C5 | gpu | **HARD** | **0.5–1.5 GPU-h** | CUDA official BLIP-VQA on 180 (`equal_cat_blip_vqa_followon`) |
| C6 | research | **HARD** | 30 min | Compare mean to **0.6135 / 0.6435**; Read sample gallery; update goal status |
| C7 | gpu | SOFT | 0.5–2 GPU-h ×2 | Texture resume shards (29 pairs) — after Equal-cat attempt or parallel on 2nd account |

### D. Lane-B notebook engineering (can do before GPU live)

| ID | Tags | Blocker | Time | Task / subtasks |
|----|------|---------|------|-----------------|
| D1 | research, cpu | SOFT | 2–4 h | Unifyментed: longrun already upgraded; keep regenerator `build_kaggle_gate_equalcat_selfcontained.py` in sync |
| D2 | cpu | SOFT | 2–3 h | Merge **gate + multiseed + extra rounds + equal-cat prep hooks** into one ≥10h “mega” notebook for deep queues |
| D3 | cpu | SOFT | 1–2 h | Auto-export ckpt → dataset script (CLI) after download |
| D4 | cpu | SOFT | 1–2 h | Progress dashboard: parse `progress.jsonl` + reward curves into REPORT |
| D5 | cpu | NONE | 1 h | CPU twin of longrun config cell (dry-run, no SD) for markdown/render checks |
| D6 | research | NONE | 30 min | MANUAL_SUBMIT + policy cross-links kept current |

### E. Mid-term model / method improvements

| ID | Tags | Blocker | Time | Task / subtasks |
|----|------|---------|------|-----------------|
| E1 | research | NONE | 2–4 h | Spec: mapper trained on **BLIP-selected Δz** from longrun (not MSE-to-teacher mean) |
| E2 | gpu | SOFT | 8–20 GPU-h | Collect selected targets at scale (post–C1) |
| E3 | gpu | SOFT | 4–12 GPU-h | Train M1/M2/M3 variants on selected targets; Equal-cat eval only after C5 protocol |
| E4 | research | NONE | 2 h | Reward schedule ablations plan (sequential vs joint; clip IR weight) — implement only if noun gate fails twice |
| E5 | cpu | NONE | 2–4 h | Noun-min CLIP BoN as always-on diagnostic comparator (already exists) |
| E6 | research | NONE | 1–2 h | Two-T4 utilization design (DataParallel vs 2 jobs) |

### F. Reporting / repo hygiene

| ID | Tags | Blocker | Time | Task / subtasks |
|----|------|---------|------|-----------------|
| F1 | research | SOFT | 2–4 h | Sync five LaTeX variants with truthful BLIP-rr / queue / policy notes (no fake Equal-cat) |
| F2 | research | NONE | 1–2 h | Root README “Latest improvement research” + Equal-cat still open |
| F3 | research | NONE | 1 h | HANDOFF + skill + AGENTS already partially updated; keep single source = this plan |
| F4 | research | SOFT | 2–3 h | Lean GitHub publish: code+notes only; **exclude** `artifacts/**/*.pt`, zips, huge PDFs |

### G. Long-term / stretch

| ID | Tags | Blocker | Time | Task / subtasks |
|----|------|---------|------|-----------------|
| G1 | gpu, research | NONE | weeks | Full 120×12 teacher export + mapper amortize of **selected** latents |
| G2 | research | NONE | days | External GPU (Colab Pro / cluster) with same self-contained recipe + provenance hashes |
| G3 | research | NONE | days | Paper-quality qualitative protocol (fixed seeds, fail galleries) |
| G4 | research | NONE | ongoing | Five drifted brainstorms → merge ideas each milestone |

---

## 3. Priority order (next 72 hours)

1. **A1–A2** — survive queue; start Lane-B longrun (**HARD**)  
2. **B1–B3, B6–B7** — CPU proofs while waiting (**NONE** blocker)  
3. **D2–D3** — harden mega-longrun / ckpt dataset tooling (**SOFT**)  
4. **C1–C6** — only after A2 download (**HARD** chain)  
5. **A5 / C7 / E*** — Dec-5 primary + texture + mapper-on-selected (**SOFT**/later)  
6. **F4** — PR split for publishable slices (below)

---

## 4. Time budget sketch (one fresh account, 30 GPU-h/week)

| Block | GPU-h | Notes |
|-------|------:|-------|
| Lane-B longrun #1 | 10–12 | Max session |
| Equal-cat 180 | 4 | After noun pass |
| CUDA BLIP score | 1 | |
| Buffer / rerun / texture | 5–10 | 2nd account parallel |
| **Reserve** | ≥3 | Don’t zero the week on failed queues |

Queue waits **do not** subtract from 30 h.

---

## 5. Explicit non-goals this week
- Claiming Equal-cat from BLIP-rr Δ  
- IR-only priority kernel as Phase A  
- Pushing thin wrapper notebooks (`.py` missing on Kaggle)  
- Thrashing resubmits at pos 1377  
- Training new MSE-to-z* mappers as the headline path  

---

## 6. Definition of done (goal)
1. `vqa_summary`-class Equal-cat mean **> 0.6135** on official protocol.  
2. Read-inspected sample set showing binding gains (bird/tin/volcano at minimum).  
3. Durable logs + reports updated without fabricated metrics.  
Until then: `clears_random_0_6135 = false`, `goal_complete = false`.
