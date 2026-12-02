# Parallel idea ranking — massive clear-feat 5k (2026-12-03)

**Branch context:** `research/laptop-cuda-continue-2026-12-02`  
**Active orchestrator:** Idea **A** (`status.json` → `"idea": "A"`)  
**Sealed project gate (unchanged):** Equal-cat Disentangled BLIP-VQA mean **> 0.6135** (`README.md`, `artifacts/kaggle_vqa_v9_primary/vqa_summary.json` random **0.6135**, teacher **0.7427**, M1 **0.5890**, M2 **0.5881**).  
**This campaign gate:** ≥ **5000** ledger rows with `success: true` and `not_equal_cat_blip: true` (`research/notes/massive_clear_feat_5k_plan_2026-12-03.md`, `schemas/binding_improvement_label_schema.json`).

**Measured campaign start (do not extrapolate):** `artifacts/reports/massive_clear_feat_5k_2026-12-03/REPORT.md`, `status.json`, `eval/summary.json` — **2** train successes, **2** majors (Δ≥0.20), **0** val attempts, **2** attempts, train success rate **1.0** (n=2 only). Smoke config in ledger: **N=8**, **shortlist=4**, wall **~20.4–20.5 s**/prompt (`ledger.jsonl` rows `color_train:0`, `color_train:1`; Δ **0.959**, **0.647**).

---

## Honesty: local BLIP slot-product ≠ Equal-cat

| Claim | Supported? | Evidence |
|-------|------------|----------|
| Slot-product Δ improves vs identity on many gate prompts | Yes (local metric) | Gate-15 merged: frac Δ>0 **0.93**, mean Δ **+0.362** — `artifacts/reports/blip_rerank_merged_2026-12-02/summary.json` (`not_equal_cat_blip: true`) |
| Read-validated binding on cherry gate cases | Partial | `artifacts/reports/clear_feat_validated_read_2026-12-02/summary.json` — bird/tin/tire PASS; cricket/volcano-decomp FAIL-CLOSED; volcano aug SOFT-PASS |
| Clears random **0.6135** | **No** | `clears_random_0_6135: false` in same pack; README § open goal |
| 5k ledger successes imply Equal-cat | **No** | Every success row must carry `not_equal_cat_blip: true` per plan + `configs/split_policy_massive_clear_feat.json` `not_equal_cat_disclaimer` |

Official Equal-cat remains a **Kaggle follow-on** (`GO_NO_GO_SCALING.md`, `split_policy` → `official_equal_cat_only_on_kaggle_followon`).

---

## Ranked parallel ideas (A → D)

Priority order for **quota spend** and engineering attention. Ranks reflect **repo evidence + fail-closed kill list**, not speculative upside.

| Rank | Idea | One-line method | Verdict | Why (artifact-backed) |
|-----:|------|-----------------|---------|-------------------------|
| **1** | **A** — Standard BLIP-rr BoN | SD-Turbo×N → CLIP noun shortlist → BLIP slot-product pick | **KEEP — mainline (running)** | Only method with broad gate-15 lift (**14/15**↑, mean Δ **+0.362**); `EXPERIMENT_MATRIX.json` **92%** quota, `priority: 1`; campaign already on Idea A with 2/2 smoke majors; `LAPTOP_GPU_CONTINUE.md` working loop |
| **2** | **B** — Aug-prompt generate, score **original** slots | Variant gen text (e.g. crater cone), rerank with unchanged attribute slots | **EXPAND — narrow, prompt-tagged** | Volcano: sep **0.50→0.70** aug clarity SOFT-PASS — `clear_feat_validated_read_2026-12-02/summary.json`, `blip_rerank_volcano_augprompt_n24_2026-12-02/`; `EXPERIMENT_MATRIX.json` **2%** quota, `shape_val:181` only; **KILL pattern:** cricket aug BLIP↑ but wrong object — same Read pack FAIL-CLOSED |
| **3** | **D** — Higher **N=32** amplify (val majors / eval probes) | Same as A with larger candidate pool on held-out prompts | **DEFER — val-gated** | Gate N=32 mean Δ **~+0.360** — `README.md`, `artifacts/reports/n32_amplify_campaign_2026-12-02/`; laptop bird/bear smoke **28.7 s** at N=32 — `massive_clear_feat_5k_2026-12-03/README.md` anchor table; **no val majors yet** (`major_val: 0`); plan: expand only if train majors **persist on val** (`massive_clear_feat_5k_plan_2026-12-03.md`) |
| **4** | **C** — Attr-decompose secondary BLIP questions | Extra per-attribute questions when compound slots ambiguous | **DEFER — after A plateaus** | Recovers mouse/rug/tin in packs — `artifacts/reports/attr_decompose_pack_2026-12-02/`, `LAPTOP_GPU_CONTINUE.md`; **cricket decomp false positive** (Δprod **+0.15**, no cricket) — `clear_feat_validated_read_2026-12-02/summary.json`; `EXPERIMENT_MATRIX.json` **5%**, trigger `compound_delta>0 but read_pending>7d` |

**Interpretation:** Run **A** until rolling train yield and val persistence are measured. Turn on **B** only on overlays (`configs/attribute_slots_overlay.json`, known volcano-like ids). Use **D** on validation waves / confirmed val majors, not to inflate train quota. Use **C** on hard-noun strata where A succeeds on metric but Read audit stalls — never as default rerank (cricket lesson).

---

## Killed / control paths (do not spend 5k quota)

From `METHOD_KILL_CRITERIA.md`, `HANDOFF.md`, `LAPTOP_GPU_CONTINUE.md`, `research/notes/massive_clear_feat_5k_plan_2026-12-03.md`:

| Path | Status | Kill / falsification signal | Primary evidence |
|------|--------|------------------------------|------------------|
| Latent MSE **M1** residual CNN | **KILLED** | Equal-cat **0.5890** < random **0.6135** | `artifacts/kaggle_vqa_v9_primary/vqa_summary.json`, README |
| **M2** CVAE / K=8 oracle | **KILLED** | **0.5881**; latent oracle ~identity | HANDOFF, `SKILL.md` refs in kill doc |
| Bottleneck MLP / HyperNoise MSE | **KILLED** | Train mem, val ≈ identity | HANDOFF durable-results |
| Amortize **ImageReward-only** TTO | **KILLED** | IR↑, binding fails (lanterns, missing nouns) | `LAPTOP_GPU_CONTINUE.md` |
| IR-only BoN as promotion path | **KILLED** | Not CompBench promotion | plan § "Do not revive" |
| **noun_min_clip** CLIP BoN | **Control only** (≤1% attempts) | Weaker than BLIP-rr on gate-15; kill row if val mean Δ **exceeds** BLIP-rr on same prompts | `EXPERIMENT_MATRIX.json` `killed_control`; `enhancement_campaign_2026-12-02` |
| Joint ReNO **as label factory** for 5k | **Out of scope** | 5k = local BLIP-rr labels; ReNO → Equal-cat path separate | `GO_NO_GO_SCALING.md`, Kaggle longrun QUEUED refs in Read pack |

Orchestrator must abort with `fail_closed_reason: method_killed_control_only` if production labeling invokes TTO / MSE mapper / IR-only pick (`METHOD_KILL_CRITERIA.md`).

---

## Keep / kill / expand criteria (per idea)

### Idea A — `blip_rerank`

| Action | Criterion | Source |
|--------|-----------|--------|
| **KEEP** | Default for all `labeling_eligible` train + gate15 rows with valid slots | `EXPERIMENT_MATRIX.json`, plan |
| **EXPAND** (raise N toward 32, increase stream coverage) | Rolling train `success` rate **≥ 15%** on assignment train tier | `massive_clear_feat_5k_plan_2026-12-03.md` |
| **KILL branch** | Last **200** consecutive train attempts with **< 30%** `success` after gate tier exhausted | `METHOD_KILL_CRITERIA.md` § campaign-level |
| **PAUSE** | Validation mean Δ **< 0** on an assignment-15 wave | `METHOD_KILL_CRITERIA.md`, `TRAIN_EVAL_PROMPT_DISJOINT_PROTOCOL.md` |

### Idea B — `volcano_augprompt`

| Action | Criterion | Source |
|--------|-----------|--------|
| **EXPAND** | Prompt on manual overlay list; metric↑ **and** Read does not fail cricket-style | `clear_feat_validated_read_2026-12-02`, kill doc `read_reject_cricket` |
| **KILL run** | High BLIP Δ but Read shows wrong object (cricket aug) | `blip_rerank_cricket_augprompt_n24_2026-12-02` row in Read pack |
| **Scope cap** | **≤ 2%** of 5k quota; default ids `shape_val:181` unless overlay extended | `EXPERIMENT_MATRIX.json` |

### Idea C — `blip_attr_decompose`

| Action | Criterion | Source |
|--------|-----------|--------|
| **EXPAND** | Idea A plateaus on hard nouns **and** decompose recovers Read-pass on **held-out seed**, not only gate cherry-picks | attr pack + cricket decomp FAIL in Read pack |
| **KILL as primary** | Decomp top frame fails Read while Δprod large | cricket rows in `clear_feat_validated_read_2026-12-02/summary.json` |

### Idea D — N=32 amplify (val / probe cells)

| Action | Criterion | Source |
|--------|-----------|--------|
| **EXPAND** | **Val** majors (Δ≥0.20 on validation prompts) replicate train-major rate on fixed val wave | plan § Idea D; `major_val` in `status.json` (currently **0**) |
| **DEFER** | Before any val persistence signal | current `eval/summary.json` `val_attempts: 0` |
| **PROBE cadence** | `eval_probe` cell: val assignment-15, every **500** train successes, does not count toward 5000 | `EXPERIMENT_MATRIX.json` |

---

## After the first **200 ledger rows** (attempts, not necessarily successes)

Treat row **200** as the first **yield + generalization checkpoint**. Do not change test split; do not tune N/shortlist from validation deltas (`TRAIN_EVAL_PROMPT_DISJOINT_PROTOCOL.md` R1, R4).

1. **Recount from `ledger.jsonl` (authoritative)**  
   - Train rolling success rate over last 200 **train** attempts (`split` ∈ train, gate15).  
   - If **< 30%** and gate-15 tier done → **stop orchestrator**, audit slot parser / `configs/attribute_slots_overlay.json` (`METHOD_KILL_CRITERIA.md`).  
   - If **≥ 15%** → continue A at planned N (smoke used N=8; matrix default **N=32**, shortlist **8** — scale per `GO_NO_GO_SCALING.md` OOM gates).

2. **Interim validation probe (before the 500-success formal wave)**  
   - Run fixed-seed BoN (**Idea A** only) on all **15** assignment validation prompts (`configs/split_policy_massive_clear_feat.json` — `eval_only_splits`).  
   - Write `artifacts/datasets/massive_clear_feat_5k_2026-12-03/eval_snapshots/eval_200rows.json` (or under report tree if dataset dir not built yet) with per-prompt `delta_blip_vs_identity`; report measured mean only (`TRAIN_EVAL_PROMPT_DISJOINT_PROTOCOL.md` R2, R4).  
   - Compare val frac Δ>0 to gate-15 prior **0.93** — expect drop; large negative mean → pause expansion (`METHOD_KILL_CRITERIA.md` validation regression).

3. **Read audit**  
   - Train: sample **1%** of successes (`TRAIN_EVAL_PROMPT_DISJOINT_PROTOCOL.md` R5).  
   - Validation: **100% Read** on any row claimed `success: true` before citing persistence.  
   - Retroactive `read_reject_cricket` / `read_reject_missing_required_noun` per kill doc.

4. **Branch decisions (fail closed)**  

   | Observation at ~200 rows | Next try |
   |--------------------------|----------|
   | Train yield OK; val mean Δ ≥ 0; ≥1 val major with Read PASS | Keep **A** on train; enable **D** (N=32) on val probe cell only |
   | Train yield OK; val flat/negative | Keep **A**; **do not** expand B/C/D quota; fix slots/confidence, not hyperparams on val |
   | Volcano-like val prompt mimics gate failure mode | Single **B** shard on overlay ids only |
   | Hard nouns: A metric↑, Read fail | **C** probe on those `prompt_id`s; separate `record_id`; do not count decomp unless Read passes |
   | Yield collapse | Stop; no parallel ideas until parser fixed |

5. **Do not do at 200 rows**  
   - MSE/M2 training, IR-only labels, or Kaggle longrun duplication without export manifest (`GO_NO_GO_SCALING.md`).  
   - Claim Equal-cat or Recovery% without official evaluator run.

---

## How to prove **validation persistence** (local, pre–Equal-cat)

Persistence means **held-out prompt_ids** generalize, not just more seeds on train prompts (`TRAIN_EVAL_PROMPT_DISJOINT_PROTOCOL.md` R2).

| Step | Requirement | Artifact / field |
|------|-------------|------------------|
| 1 | Prompt-disjoint val run (15 assignment prompts), frozen A config | `split` = `validation`, `counts_toward_5000: false` per matrix |
| 2 | Report `mean_delta_by_prompt` train vs validation | eval snapshots + ledger aggregates |
| 3 | Track **majors on val**: `major_improvement` with Δ≥0.20 | `status.json` `major_val` (target: >0 with n≥15 attempts) |
| 4 | **100% Read** on val successes before any “persists” claim | Read pack pattern from `clear_feat_validated_read_2026-12-02/` |
| 5 | Optional stricter probe: Idea **D** N=32 on same val prompts without tuning from results | `n32_amplify_campaign_2026-12-02` as precedent only |
| 6 | **Promotion to project gate** | Official Equal-cat on sealed split — `research/PROJECT_BRIEF.md`; not inferable from local Δ |

**Failure criteria (no persistence claim):** val mean Δ **< 0** on two consecutive waves (`GO_NO_GO_SCALING.md`); val majors only on metric with Read FAIL (cricket/decomp pattern); train success rate high but val frac Δ>0 ≪ gate **0.93** without documented category shift.

---

## Evidence index (cited above)

| Topic | Path |
|-------|------|
| Campaign plan + idea table | `research/notes/massive_clear_feat_5k_plan_2026-12-03.md` |
| Live counters | `artifacts/reports/massive_clear_feat_5k_2026-12-03/status.json`, `eval/summary.json`, `ledger.jsonl` |
| Method quotas | `artifacts/reports/massive_clear_feat_5k_2026-12-03/EXPERIMENT_MATRIX.json` |
| Kills | `artifacts/reports/massive_clear_feat_5k_2026-12-03/METHOD_KILL_CRITERIA.md` |
| Splits / val honesty | `artifacts/reports/massive_clear_feat_5k_2026-12-03/TRAIN_EVAL_PROMPT_DISJOINT_PROTOCOL.md`, `configs/split_policy_massive_clear_feat.json` |
| Scaling gates | `artifacts/reports/massive_clear_feat_5k_2026-12-03/GO_NO_GO_SCALING.md` |
| Gate-15 BLIP-rr merge | `artifacts/reports/blip_rerank_merged_2026-12-02/summary.json` |
| Read-validated gallery | `artifacts/reports/clear_feat_validated_read_2026-12-02/summary.json` |
| Laptop path + falsifications | `research/notes/agent-handoff/LAPTOP_GPU_CONTINUE.md`, `research/notes/agent-handoff/HANDOFF.md` |
| Sealed Equal-cat table | `README.md` |
| Assignment scope | `research/PROJECT_BRIEF.md` |

---

## Open questions (not resolved in repo)

- Prompt bank build + checksum at scale (`PROMPT_BANK_EXPANSION.md` — builder `src/build_massive_clear_feat_prompt_bank.py` listed; campaign ledger still shows **2** prompts only).  
- Whether train-tier yield at **N=32** / shortlist **8** matches gate-15 at **6 GB** without `infrastructure_oom` (pre-flight in `GO_NO_GO_SCALING.md`).  
- Manifest `DRAFT_REQUIRES_INDEPENDENT_SEMANTIC_REVIEW` — cross-split leakage tool exists but semantic review status unsealed (`split_policy`).

**Researcher stance:** Idea **A** is the only path justified for bulk quota today. Ideas **B/C/D** are evidence-backed **conditional amplifiers**, not parallel bets of equal prior. Killed mapper/TTO paths stay dead until new **Equal-cat** measurements falsify the current audit — none exist in repo as of the measured 2-row smoke.