# Researcher: top breakthrough bets (2026-12-04)

**Role:** Researcher (fail-closed). **Grounding:** live campaign `artifacts/reports/massive_clear_feat_5k_2026-12-03/` (`status.json`, `GOAL_STATUS.md`, `eval/persistence_report.md`, H1/H2/T1/H5 assessments, `VAL_PERSISTENCE_AUDIT_2026-12-04.md`).  
**Open gates:** (A) sealed Equal-cat Disentangled BLIP-VQA mean **> 0.6135** (random; teacher **0.7427** in `artifacts/kaggle_vqa_v9_primary/vqa_summary.json`); (B) more **Read-validated** binding majors on **val** that match Tier-A persistence (**attempt success train ≈ 0.443, val ≈ 0.428**, major prompts **1018 / 130** train/val).  
**Honesty:** all Tier-A campaign metrics are local BLIP slot-product; **`not_equal_cat_blip: true`**. No fabricated Equal-cat scores.

**Campaign snapshot (2026-12-04):** train-quota **~2111 / 5000**, **~110 succ/h**, Idea **A** live (**N=8**, **shortlist=8**, streams active, flock `/tmp/riml_massive_clear_feat.lock`). Kaggle primary quota API **403**; Equal-cat staging `dry_run_ok` only (`EQUAL_CAT_STAGING.md`).

---

## Executive ranking (impact × feasibility on laptop CUDA during 5k bank)

| Rank | Bet | Verdict | Impact (Equal-cat / Read-val) | Feasibility (laptop, parallel to 5k) | Score |
|-----:|-----|---------|------------------------------|--------------------------------------|-------|
| 1 | **Conditional N=32 + sl=8 escalate** on Read FAIL-CLOSED / val majors | **KEEP** | High Read-val; indirect Equal-cat (better noun gate inputs) | **High** (9–15 min idle GPU; proven **9/15** Read lift) | ★★★★★ |
| 2 | **Phase A joint ReNO gate → noun Read → Equal-cat 180** | **KEEP** | **Only** measured path to **> 0.6135** at teacher scale | **Low now** (quota 403); prep **High** | ★★★★☆ |
| 3 | **BoN winner → short joint multi-reward latent refine** (not mapper, not IR-only) | **KEEP (probe)** | High Equal-cat if gate nouns bind | **Medium** (VRAM/time; 15-prompt micro) | ★★★★☆ |
| 4 | **Volcano-only Idea B overlay** (`shape_val:181` class) | **KEEP (narrow)** | Medium Read; weak Equal-cat alone | **High** (~1–2 min idle GPU) | ★★★☆☆ |
| 5 | **Tier-B–gated val panel + official Equal-cat calibration shard** | **KEEP** | Closes **local ≠ sealed** risk; enables honest promotion | **High** CPU; **Medium** GPU for 30–60 img shard | ★★★☆☆ |

**Impact × feasibility** weights: Read-val majors and idle-laptop probes rank above quota-blocked Equal-cat until **2026-12-05**, but bet **#2** stays #2 because it is the unique seal metric unlock.

---

## Top 5 bets (one paragraph each)

### 1. Conditional N=32 + shortlist=8 escalation (capacity routing) — **KEEP**

**Rationale.** H1 on a fixed 15-id panel is **SUPPORTED**: Read PASS+SOFT rose **1/15 → 9/15** with **N=32, shortlist=8** vs N=8 (`H1_N32_ASSESSMENT_2026-12-03.md`), while Tier-A persistence on val remains **supported** at the attempt level (`VAL_PERSISTENCE_AUDIT_2026-12-04.md`). The dominant ledger fail class remains `best_equals_identity` (~681): at **N=8** the generator often never supplies a bird/mouse/cake frame CLIP can shortlist, so reranking cannot help. Routing **hard clusters only** (val majors still FAIL-CLOSED: `color_val:135`, `color_val:174`, `shape_val:8`, etc.) to an **idle-GPU** N=32 lane preserves **~110 succ/h** on the main bank and attacks the binding failures that BLIP-rr majors alone do not fix (Evaluator: Tier-B val persistence **weak**, ~13% Read-audited). **Kill:** extend panel and N=32 Read PASS+SOFT **≤** N=8 on **≥5** pri-0 ids (already falsified for **shortlist=4**, not N↑). **Does not claim** Equal-cat.

### 2. Phase A joint ReNO gate → noun Read → Equal-cat 180 — **KEEP**

**Rationale.** Audited Equal-cat means: random **0.6135**, teacher **0.7427**, falsified **M1 0.5890 / M2 0.5881** (`AGENTS.md`, `vqa_summary.json`). Amortized latent MSE and ImageReward-only TTO are **settled kills**; the remaining **positive** evidence is **inference-time** joint four-reward ReNO (50-point teacher protocol) with **joint argmin selection**, not IR-only (`short_reno_gate` selection checks in durable log). Local clear-feat can inflate BLIP-rr Δ without Read nouns; it **cannot** substitute for the sealed 180-pair evaluator (`EQUAL_CAT_STAGING.md`, dry_run_ok). Laptop work stays **staging + Read checklists**; **execution** needs Kaggle T4 after quota refresh (~**2026-12-05**). **Kill:** promoting IR-only kernels, loss-drop-as-pass, or laptop BLIP-rr as Equal-cat proxy. **Feasibility now:** blocked on API; **impact:** dominates if it clears bird / square tin / volcano (`artifacts/gate_dec5_acceptance_checklist.md`).

### 3. BoN winner → short joint multi-reward latent refine (hybrid) — **KEEP (probe)**

**Rationale.** This bet **does not** repeat falsified **offline mappers** (MSE → ≈ identity) or **IR-only TTO** (binding regressions). Hypothesis: take the **BLIP-rr best latent** at **N=32** (where H1 already finds birds) and run **5–10 step joint ReNO** (HPS+IR+CLIP+PickScore, same weights as teacher) **starting from that noise**, then re-score with original slots—bridging cheap BoN with the teacher manifold that reached **0.7427**. Fail-closed if refine **drops** Read nouns or only lifts ImageReward (lantern/stoplight pattern). **Feasibility on RTX 4050:** one prompt × micro-steps when flock frees (**~5–15 min** for 3–5 gate ids); too heavy for streams=6 mainline. **Kill:** any result used to restart M1/M2 training targets or claim Equal-cat without Phase B grid.

### 4. Volcano-only Idea B aug overlay — **KEEP (narrow); general geometry — KILL**

**Rationale.** H5/B1 is **PARTIAL**: Tier-A **7/7** on a geometry panel, but Read PASS+SOFT **1/6**—only **`shape_val:181`** volcano reached **SOFT-PASS**; triangular pyramid / glyph ids stayed FAIL-CLOSED despite Δ≈0.8 (`H5_B1_IDEAB_ASSESSMENT.md`), matching earlier aug-prompt volcano evidence (`blip_rerank_volcano_augprompt_n24_2026-12-02`). **Keep** overlay gen_text **only** for volcano/twin-peak stock ids in `configs/attribute_slots_overlay.json`, scoring **original** CompBench slots; **kill** Idea B as a category-wide fix or any **cricket-style** metric↑/wrong-object Read. **Impact:** incremental Read on shape val, not seal metric alone. **Feasibility:** best **1–2 min** idle GPU microprobe after bet #1 queue.

### 5. Tier-B–gated val persistence + Equal-cat calibration shard — **KEEP**

**Rationale.** Tier-A val persistence (**supported**) is necessary but insufficient: Evaluator flagged **overclaim** if “persistence” omits Tier-B (val Read audits thin; **11/28 FAIL-CLOSED** in transfer audit snapshot). Breakthrough toward **trustworthy** val majors requires **R5 Read on stratified val successes** (color/shape/texture, top Δ) and a **small official** Disentangled run (e.g. 30–60 images, predeclared prompt_ids) to quantify **local product − Equal-cat** gap—`equal_cat_blip_vqa_followon.py` is ready to dry-run, not to fabricate beat-0.6135. **CPU-parallel now:** expand Read queue from `READ_QUEUE_RANKING.md`, fix prompt_id/text checksums; **GPU:** only after gate nouns or on Dec-5 quota for shard scoring. **Kill:** counting BLIP-rr successes toward Equal-cat without sealed weights and spaCy-aligned questions.

---

## Explicit KILL ledger (do not repackage as “bets”)

| Idea | Verdict | Evidence pin |
|------|---------|----------------|
| M1/M2/M3 latent MSE, HyperNoise, FiLM, bottleneck MLP, CVAE on `z*` | **KILL** | Val ≈ identity; M1 **0.5890**, M2 **0.5881** < random |
| ImageReward-only TTO / `reno-short-tto-priority` promotion | **KILL** | Missing bird/tin/volcano; binding fails |
| H2 shortlist **4** for rare nouns | **KILL** | Mean Δ **−0.088** vs sl=8; `H2_SHORTLIST4_VS_H1.md` |
| T1 texture **N=32** identity-tied amplify | **KILL** | **0/6** Tier-A success; `T1_TEXTURE_IDENTITY_ASSESSMENT.md` |
| Idea B for **general** fine geometry (glyph, triangular table, etc.) | **KILL** | Read **1/6**; only volcano SOFT-PASS |
| H3 **min-slot** as primary breakthrough | **KILL (interim)** | Product ≈ min on FAIL-CLOSED majors; wrong semantics, not single-slot wins (`H3_OFFLINE_MINSLOT_DIAGNOSTIC_2026-12-03.md`) |
| H4 parser as urgent breakthrough | **DEPRIORITIZE** | **98.2%** derive coverage in source; gains need natural re-queue, not campaign restart |
| Local BLIP-rr mean / campaign success rate as Equal-cat | **KILL** | `not_equal_cat_blip`; persistence ≠ seal |
| Global N=32 on main campaign mid-5k | **KILL** | Throughput collapse (~4× wall); use **conditional** idle lane only |

---

## Question / hypothesis map

| Question | Working hypothesis | Falsifier |
|----------|-------------------|-----------|
| Can we grow **Read-valid val majors** without stopping 5k? | Hard ids need **N=32+sl=8**, not more N=8 streams | N=32 Read ≤ N=8 on extended pri-0 panel |
| Can we beat **0.6135** without teacher amortization? | **Joint ReNO** at inference (gate + 180 grid) | Official mean ≤ random after noun pass |
| Does clear-feat transfer to seal metric? | Correlated but **biased**; need calibration shard | Shard shows local rank ≠ official rank with no lift |
| Can aug-prompt fix shape val? | **Volcano-only** | Geometry panel Read ≤ plain A |

---

## Evidence table (claims ↔ sources)

| Claim | Status | Source |
|-------|--------|--------|
| Val attempt success ≈ train | **Established** | `VAL_PERSISTENCE_AUDIT_2026-12-04.md` |
| N=32 Read lift on hard panel | **Established** | `H1_N32_ASSESSMENT_2026-12-03.md` |
| sl=4 worse than sl=8 | **Established** | `H2_SHORTLIST4_VS_H1.md` |
| Texture N-amplify dead end | **Established** | `T1_TEXTURE_IDENTITY_ASSESSMENT.md` |
| Volcano overlay partial | **Established** | `H5_B1_IDEAB_ASSESSMENT.md` |
| Equal-cat not measured this campaign | **Established** | `GOAL_STATUS.md`, `EQUAL_CAT_STAGING.md` |
| Teacher > random on seal metric | **Established** | `vqa_summary.json` |
| MSE mappers < random | **Established** | same + `HANDOFF.md` |

---

## Proposed experiments (next 48–72 h, laptop-first)

1. **Idle A1′:** N=32 / sl=8 / Idea A on **pri-0** `READ_QUEUE_RANKING` FAIL-CLOSED val ids not in first H1 wave (include `color_val:135`, `color_val:174`, `shape_val:8`).
2. **Idle B1:** Idea B **only** `shape_val:181` (+ optional single twin-peak id); wrong-object → permanent overlay kill.
3. **CPU:** Tier-B Read to **≥50%** of val majors (stratified); update persistence narrative with Tier A **and** Tier B qualifiers.
4. **Dec-5:** autopush `kaggle_short_reno_gate`; noun Read; then `equal_cat_180` if gate passes.
5. **Hybrid probe (if MPS/CUDA free >30 min):** joint refine ×3 gate latents from N=32 winners; Read before any metric claim.

---

## Single best immediate GPU-idle probe

**When flock frees:** run **Bet #1** — **H1 N=32, shortlist=8, Idea A** on the **pri-0 FAIL-CLOSED val major** panel (extends proven 15-id wave; highest measured Read ROI, ~9–12 min exclusive GPU).

```bash
flock -n /tmp/riml_massive_clear_feat.lock \
  .venv/bin/python -u src/massive_clear_feat_campaign.py \
  --split all --streams 1 --n 32 --shortlist 8 --idea A \
  --prompt-ids "color_val:135,color_val:136,color_val:174,color_val:19,color_val:12,color_val:51,shape_val:83,shape_val:8" \
  --blip-device cpu --device cuda --target-successes 9999 \
  --out artifacts/reports/massive_clear_feat_5k_2026-12-03/amplify_n32/READ_FAILCLOSED_WAVE_R2
```

**Success:** Read PASS+SOFT on **`color_val:135`** and/or **`color_val:174`** where N=8 remained FAIL-CLOSED; maintain **`color_val:136`** PASS. **Kill:** panel Read ≤ prior N=8 arm.  
**Do not run** while Idea A holds the lock without `flock -n` success.

**Second in queue (only if wave R2 finishes with wall to spare):** volcano **Bet #4** one-id Idea B (`GPU_IDLE_QUEUE.md` § B1).

---

## Unresolved assumptions

- Local BLIP slot-product tracks **ranking** on seal metric for **same** PNGs (uncalibrated; shard needed).
- Laptop can hold **SD-Turbo + short joint ReNO** without OOM (untested at bet #3 scale).
- Kaggle quota refresh **2026-12-05** restores primary push (API **403** as of last poll).
- Campaign **shortlist=8** on mainline matches H1 idle arms (H2 sl=4 **killed**).

---

## Return summary (parent agent)

| Rank | Bet | Keep/Kill |
|-----:|-----|-----------|
| 1 | Conditional N=32 + sl=8 on hard/val FAIL-CLOSED | **KEEP** |
| 2 | Joint ReNO gate → Equal-cat 180 | **KEEP** |
| 3 | BoN winner + micro joint ReNO refine | **KEEP (probe)** |
| 4 | Volcano-only Idea B | **KEEP narrow** / **KILL general** |
| 5 | Tier-B val Read + Equal-cat calibration shard | **KEEP** |

**Best immediate GPU-idle probe:** **N=32 / sl=8 / Idea A** `READ_FAILCLOSED_WAVE_R2` (command above).

_Generated 2026-12-04 — Researcher subagent; no Equal-cat score claimed._