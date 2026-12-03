# Evaluator goal audit — massive clear-feat → ACTIVE GOAL

**Auditor:** Evaluator subagent (independent, fail-closed)  
**OUT:** `artifacts/reports/massive_clear_feat_5k_2026-12-03/`  
**Audit UTC:** `2026-12-03T12:12Z`  
**Live CUDA:** **not stopped** (campaign PID `2860740` holding ~2.6 GB VRAM; watchdog + BLIP server + monitors alive)  
**Metric class of campaign:** Tier A local BLIP slot-product rerank (`not_equal_cat_blip: true`) + sparse Tier B agent Read  
**ACTIVE GOAL (project):** sealed Equal-cat Disentangled BLIP-VQA **> 0.6135** with Read-validated binding (prefer ≥0.6435; teacher ref ~0.7427)

Hard rules applied: Tier A BLIP-rr ≠ Equal-cat; random **0.6135** not beaten without a sealed score; stock CompBench only; fail-closed on overclaims.

---

## Overall verdict

| | |
|--|--|
| **ACTIVE GOAL complete?** | **NO — FAIL / incomplete** |
| Campaign progress useful? | **Yes as a Tier A label factory + diagnostic** (~24% of 5k train quota; val metric persistence supported) |
| Breakthrough vs sealed baselines? | **Not demonstrated** |
| Safe claim now | Idea A BLIP-rr yields majors that **metric-persist** on held-out CompBench val; some Read PASS/SOFT cases exist; Equal-cat gate **open** |

---

## Requirement-by-requirement scorecard

| # | GOAL requirement | Verdict | Evidence (this audit) |
|---|------------------|---------|------------------------|
| 1 | ≥**5000** successfully labeled **improved train-quota** samples | **FAIL** | Live ledger recount: train `success:true` = **1213 / 5000** (**24.3%**). `status.json` `n_success_quota_train=1213`, `quota_excludes_val=true`. Val successes (**187**) correctly excluded from quota. Target unmet by **~3787**. |
| 2 | Distinct major-improvement cases | **PARTIAL** | Tier A majors: train **768** (`major_improvement`), **701** unique train `prompt_id`s; val majors **126** / **126** unique. Artifact PNGs match successes (**1398** non-identity under `successes/`). Tier B Read on majors: **51** audits → PASS **21**, SOFT-PASS **13**, FAIL-CLOSED **17** (PASS+SOFT **34/51 ≈ 67%** among audited — **not** the full major bank). Many high-Δ majors remain Read FAIL-CLOSED (bird/geometry/attribute-swap). Distinct *metric* majors: abundant; distinct *Read-validated* majors: sparse sample only. |
| 3 | Persistence on held-out eval | **PARTIAL** (Tier A **PASS**; Tier B **FAIL/weak**) | `eval/persistence_report.json` (`~12:11Z`): val attempts **435**, succ **187**, majors **126**; train/val major_rate **0.2907 / 0.2897**; gates G1–G6 **pass**; `verdict: supported`; `equal_cat_blip_claimed: false`. Prompt-disjoint CompBench train/val (prior transfer audit: empty id/text overlap). **Caveat:** protocol itself is BLIP-rr-only; R5 / Read coverage of val successes still thin vs 187 val successes; texture_val n=50 ≪ color_val 300. Do **not** promote as Equal-cat persistence. |
| 4 | Continuous push / report | **PASS** (ops) | `status.json` / `REPORT.md` / `persistence_report.*` mtimes ≈ live (age ~0–1 min at audit). Watchdog `run_massive_clear_feat_watchdog.sh`, `push_massive_clear_feat_progress.sh` loops, live CLI + web monitor, TB `:6006`. Parallel agent notes refreshed (`PARALLEL_AGENTS_STATUS.md`, Researcher/ML/H3). **Stale risk:** `BREAKTHROUGH_INTERIM.md` lagged (~1173 vs live ~1213) and uses “breakthrough” language — do not treat as authoritative quota. |
| 5 | Verified breakthrough vs baselines, movement toward sealed Equal-cat **>0.6135** with Read-validated binding | **FAIL** | **No** sealed Equal-cat score for this campaign. `EQUAL_CAT_STAGING.md` + `artifacts/equal_cat_blip_vqa_followon/dry_run.json`: `ran_vqa=false`, `n_images_scored=0`, `clears_random_0_6135=false`. Historical sealed refs only (`kaggle_vqa_v9_primary/vqa_summary.json`): Equal-cat means random **0.6135**, teacher **~0.7427**, M1 **0.5890**, M2 **0.5881** — clear-feat Idea A is **not** in that table. Tier A success/major **rates must not** be compared to 0.6135. Read binding: mixed; noun gate bird/tin/volcano not jointly Read-cleared for Equal-cat launch. |

**Aggregate:** **4/5 requirements incomplete or fail** on the ACTIVE GOAL bar; only continuous reporting clearly passes. Overall: **NOT COMPLETE**.

---

## Snapshot numbers (recomputed)

| Quantity | Value |
|----------|------:|
| Ledger rows | 3067 |
| Train successes (quota) | **1213** |
| Val successes (eval only) | 187 |
| Train / val majors (Δ≥0.20) | 768 / 126 |
| Unique train major prompts | 701 |
| Unique train success prompts | 1089 |
| Attempts (train/val) | ~2629+ / 435 |
| Errors | 150 (mostly `cannot_derive_slots`) |
| Idea | A only in ledger |
| `not_equal_cat_blip` on all rows | **true** |

Sources: live `ledger.jsonl` recount + `status.json` at audit time. Persistence JSON may lag by a few rows; direction stable.

---

## Finding severity list

### Blockers (ACTIVE GOAL)

1. **B1 — No sealed Equal-cat >0.6135**  
   Severity: **blocker**. Evidence: dry-run / staging only; 0 images scored. Cannot claim movement *on the sealed metric*.

2. **B2 — Train-quota 5000 unmet (~24%)**  
   Severity: **blocker** for campaign Tier A completion gate (`GO_NO_GO_SCALING.md` “declare 5,000 quota met”). Campaign still live — continue; do not declare done.

3. **B3 — Read-validated binding far from campaign-scale**  
   Severity: **blocker** for “clear-feat breakthrough” wording. ~⅓ of audited majors FAIL-CLOSED; unaudited majors ≫ audited. H3 offline min-slot check: FAIL-CLOSED highs often have **both** slots high — product scorer agrees with wrong semantics → Tier A majors ≠ binding.

### Serious (threats to validity / honesty)

4. **S1 — Language risk in `BREAKTHROUGH_INTERIM.md`**  
   Title implies breakthrough while body correctly says Equal-cat not measured. Combined with stale counts → overclaim surface. Prefer rename/refresh to “interim status”; never equate Tier A rates to Equal-cat.

5. **S2 — Val category imbalance**  
   color_val 300 vs shape_val 85 vs texture_val 50. Overall persistence **supported**, but shape/texture CIs wide; color is the soft transfer spot (~−5 pp succ). Prior `EVAL_TRANSFER_AUDIT.md` still stands on Tier B weakness.

6. **S3 — Multi-stream reuse ≠ new data**  
   Stock CompBench only (`DATASET_PROVENANCE.md`). 5k successes will resample the same ~3k prompts. Distinct prompt coverage for majors (**701** train) is the meaningful diversity metric — not attempt count alone.

### Suggestions (non-blocking)

7. Keep generating under Idea A; idle N=32 / Idea B waves per ML plan **after** CUDA free — do not preempt live streams.  
8. Persist shortlist scores (`H3` blocked without them).  
9. Refresh `BREAKTHROUGH_INTERIM.md` from `status.json` or drop the file.  
10. When Kaggle GPU returns (~2026-12-05): noun Read gate → sealed Equal-cat only; never promote laptop BLIP-rr.

---

## What *is* supported (fail-closed positives)

- Idea A pipeline produces **real on-disk** identity vs best PNGs + sidecars for labeled successes.  
- Train↔val **metric** major rates match closely; persistence gates pass with honest `not_equal_cat_blip` disclosure.  
- Reporting stack is live and largely honest that Equal-cat remains open (`REPORT.md`, persistence eval, Researcher/ML notes).  
- Counter hygiene improved vs earlier transfer audit: `n_success_quota_train` excludes val.  
- Stock CompBench prompt bank; no fabricated Equal-cat number found in OUT.

---

## What is *not* supported

- ACTIVE GOAL completion.  
- “Breakthrough” vs random/teacher/M1/M2 on Equal-cat.  
- Equating campaign success_rate (~0.46) or major_rate (~0.29) with Equal-cat BLIP-VQA.  
- Claiming Read-validated persistence across the val success set.  
- Claiming ≥5000 improved train labels.

---

## Reproduction (read-only)

```bash
# Do not kill campaign / flock
python3 - <<'PY'
import json
from pathlib import Path
from collections import Counter
root = Path("artifacts/reports/massive_clear_feat_5k_2026-12-03")
print(json.load(open(root/"status.json")))
print(json.load(open(root/"eval/persistence_report.json"))["persistence"]["verdict"])
ra=json.load(open(root/"read_audit_majors_2026-12-03.json"))
print(Counter(a["verdict"] for a in ra["audits"]))
print(json.load(open("artifacts/equal_cat_blip_vqa_followon/dry_run.json"))["clears_random_0_6135"])
PY
# Optional refresh (CPU; safe beside GPU if it only reads ledger):
# python src/massive_clear_feat_eval_persist.py
```

---

## Residual uncertainty

- Live counts advance every ~10 s; this audit freezes ~1213 train successes — regenerate before external citation.  
- Read audits are agent-inspected, not multi-rater; SOFT-PASS is not full binding.  
- `vqa_summary.json` notes compatibility-adapted evaluator — sealed Equal-cat for *this* method still requires a fresh official run.  
- Amplify N=32 bird PASS is a capacity existence proof, not Equal-cat.

---

## Bottom line for parent / parallel agents

| Ask | Answer |
|-----|--------|
| Stop CUDA? | **No** |
| 5k done? | **No (~24%)** |
| Majors exist / persist (Tier A)? | **Yes / yes (metric)** |
| Equal-cat >0.6135? | **No sealed score — FAIL** |
| Overall ACTIVE GOAL | **NOT COMPLETE** |
