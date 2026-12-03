# Evaluator audit — transfer / persistence (massive clear-feat 5k)

**Auditor:** Evaluator subagent (fail-closed)  
**Campaign out:** `artifacts/reports/massive_clear_feat_5k_2026-12-03/`  
**Audit snapshot:** live ledger + `status.json` at ~2026-12-03T11:35Z (campaign GPU **left running**; not stopped)  
**Companion numbers:** `analysis/EVAL_TRANSFER_AUDIT_SNAP.json`  
**Scope:** val persistence claim, split policy, Read vs metric gaps, category imbalance, dataset extension  
**Out of scope:** Equal-cat BLIP-VQA score (not measured); killing or restarting the live process

---

## Executive verdict

| Claim | Verdict | One-line basis |
|-------|---------|----------------|
| **Metric (Tier A) val persistence** under `EVAL_PERSISTENCE_PROTOCOL.md` gates | **supported** | train major_rate ≈ **0.288** vs val ≈ **0.282** (ratio ≈ **0.98**); val_attempts **390** ≥ 30 |
| **Read / binding (Tier B) val persistence** | **weak** | only **22 / 164** val successes Read-audited (~13%); **11 / 28** audits **FAIL-CLOSED** |
| **Equal-cat / beat random 0.6135** | **not demonstrated** | explicitly unmeasured; staging only |
| **Current reporting overclaims?** | **FAIL (overclaims)** | `BREAKTHROUGH_INTERIM.md` states `Val persistence: supported` without Tier-B / texture / R5 caveats; val successes counted in `/5000` |

**Bottom line:** Tier A BLIP-rr majors **do** transfer to held-out CompBench val prompts at similar rates. That is **not** a breakthrough on sealed Equal-cat, and it is **not** yet Read-validated generalization under the campaign’s own R5 rule.

---

## 1. Ledger recomputation vs `eval/persistence_report.json`

### Live recomputation (this audit)

| split | attempts | successes | majors (Δ≥0.20) | success_rate | major_rate |
|-------|----------|-----------|-----------------|--------------|------------|
| train | 2473 | 1128 | 713 | 0.4561 | **0.2883** |
| val   | 390  | 164  | 110 | 0.4205 | **0.2821** |

- **val/train major_rate ratio** ≈ **0.980** (G5 floor = 0.25 × train → easily pass).
- **Major flags:** 0 mismatches vs recomputing `delta_blip_vs_identity ≥ 0.20` among successes.
- **Prompt-id overlap train∩val:** empty; **text overlap:** empty (prompt-disjoint at CompBench file level).
- **Unique-prompt framing:** val is 1 attempt/prompt (390 prompts); train has multi-stream reuse (2100 unique prompts, 362 with >1 attempt). Attempt-level rates are still the protocol unit.

### Persistence report on disk (slightly stale)

`eval/persistence_report.json` (`generated_at` 2026-12-03T11:32:36Z, `n_ledger_rows` **2857** vs live **~2863**):

| split | attempts | successes | majors | major_rate | bootstrap major 95% CI |
|-------|----------|-----------|--------|------------|-------------------------|
| train | 2453→2467 in later refresh | … | … | ~0.287–0.288 | [0.269, 0.305] |
| val   | **390** | **164** | **110** | **0.2821** | **[0.238, 0.328]** |

Gates G1–G6 all **pass**; `verdict: supported`; `not_equal_cat_blip: true`; `equal_cat_blip_claimed: false`.

**Integrity note:** report lags the live GPU writer by a few dozen rows. Direction and val block are stable (val_attempts stuck at 390 while train continues). Regenerate before any external citation: `python src/massive_clear_feat_eval_persist.py`.

### Protocol-supported vs claim-permitted

Per `EVAL_PERSISTENCE_PROTOCOL.md`, metric persistence is **supported**. The same doc (and `TRAIN_EVAL_PROMPT_DISJOINT_PROTOCOL.md` **R5**) states this does **not** prove visual binding without Read on val successes. Using the word “persistence” without the Tier A qualifier is the primary honesty failure mode.

---

## 2. Split-policy compliance

Artifacts: `configs/split_policy_massive_clear_feat.json`, `TRAIN_EVAL_PROMPT_DISJOINT_PROTOCOL.md`.

| Rule | Expected | Observed | Status |
|------|----------|----------|--------|
| Prompt-disjoint train vs val texts | no shared strings | 0 overlap | **PASS** |
| Eval-only val/test not toward 5k | `labeling_eligible_splits = [train, gate15_holdout]`; orchestrator must not increment 5k on validation | `status.success_total` includes **val=164**; REPORT shows `successes: N/5000 (train=…, val=…)` | **FAIL** |
| `labeling_eligible` on ledger | bank field copied | field **absent** on ledger rows | **FAIL** (checklist open) |
| CompBench full-val waves | max 50 prompts/wave after every 500 train successes; primary local metric = mean Δ on validation | Campaign ran large front-loaded val (color_val **300/300**, shape_val **85/300**, texture_val **5/300**) via `--split all`, not the 15-prompt manifest wave | **PARTIAL** — prompt-disjoint OK; cadence/policy shape not followed |
| Sealed test unused for tuning | test forbidden for N/shortlist fishing | No test-split ledger rows seen | **PASS** (so far) |
| Assignment 90/15/15 manifest | candidate for sealed Equal-cat path | Campaign uses **full** CompBench `{color,shape,texture}_{train,val}.txt` (700/300) — allowed for this diagnostic campaign, **not** the sealed 120-prompt Equal-cat split | **PASS with disclosure** |
| Indexing | plan text said 1-based; campaign uses **0-based** `line_idx` | Texts match stock lines; no fabricated ids | **PASS** (doc drift only) |

**Severity:** Counting val toward `/5000` inflates quota progress and muddies “label factory vs eval” — fix counters before claiming Tier A ≥5000 complete.

---

## 3. Metric-vs-Read gaps (`read_audit_majors_2026-12-03.json`)

| Quantity | Value |
|----------|------:|
| Tier A metric successes (live) | **~1292** |
| Read audits in file | **28** |
| PASS | 10 |
| SOFT-PASS | 7 |
| FAIL-CLOSED | **11** (~39% of audits) |
| `tier_b_pass_count` field | **17** (PASS+SOFT; includes 1 amplify N=32 PASS) |
| Val successes | **164** |
| Val successes with any Read | **22** (~**13%**) |
| Val majors (Tier A) | **110** |
| Val majors unaudited | **~88** |

### Material counterexamples (high Δ, Read FAIL)

These falsify “major Δ ⇒ binding fixed”:

| prompt_id | Δ | Read |
|-----------|--:|------|
| `color_val:136` (N=8) | 0.738 | FAIL — no clear brown bird |
| `shape_val:8` | 0.935 | FAIL — not pentagonal sign + pyramidal paperweight |
| `shape_val:14` | 0.899 | FAIL — holders not pentagonal |
| `texture_train:161` | 0.958 | FAIL — wrong objects entirely |
| `color_val:51` | 0.794 | FAIL — attributes swapped |
| `color_val:19` | 0.817 | FAIL — “cake” unreadable |

**Amplify caveat:** `color_val:136` N=32 amplify is Read **PASS**, while campaign N=8 is FAIL — do not collapse amplify into campaign Tier A persistence.

**R5 gap:** protocol requires **100% Read** on validation successes before citing generalization. Current coverage **~13%** → external “val persists” language must stay **metric-only** or be withdrawn.

---

## 4. Category imbalance (esp. `texture_val`)

| cat_split | attempts | successes | majors |
|-----------|----------|-----------|--------|
| color_train | 1056 | 464 | 313 |
| shape_train | 700 | 313 | 199 |
| texture_train | 717 | 351 | 201 |
| color_val | **300** | 118 | **81** (74% of val majors) |
| shape_val | **85** | 45 | 28 |
| texture_val | **5** | **1** | **1** |

**Risk:** Aggregate val major_rate ≈ train is **color-dominated**. Texture generalization is **not** established (n_attempts=5). Equal-cat mean requires Color/Shape/**Texture** — texture undersampling can falsely green-light transfer.

---

## 5. Dataset extension check

| Check | Result |
|-------|--------|
| Prompt texts ⊆ CompBench stock `.txt` | **Yes — 0 non-stock texts** |
| Sources | `data/external/T2I-CompBench/examples/dataset` (preferred) ≡ `examples/dataset` (SHA256 match per file) |
| Expansion mechanism | **multi-stream / multi-attempt** on same prompt_ids (`streams=6`), not new prompts |
| Extra dirs | `amplify_n32/` is a separate N=32 probe on existing val id — not a dataset extension |

**Verdict:** dataset **was not extended**. Parent snap note (“streams expand attempts not dataset”) is correct.

---

## 6. Tier A vs Tier B honesty table

| Tier | Definition | Live count (approx) | May claim | Must not claim |
|------|------------|--------------------:|-----------|----------------|
| **A** | Ledger `success: true` (Δ≥0.05, slot floors, PNG on disk); `not_equal_cat_blip` | **~1292** / 5000 target; majors **~823** (val majors **110**) | “BLIP-rr labeled improvement rate”; metric val persistence per gates | Equal-cat; “binding validated”; beat **0.6135** |
| **B** | Tier A + agent Read PASS/SOFT-PASS on identity vs pick | **17** passish / 28 audits; **≪** val success set | Sparse qualitative support; N=32 bird case | Campaign-scale clear-feat breakthrough; 5k Read-validated bank |
| **C (sealed)** | Official Disentangled BLIP-VQA Equal-cat mean | **absent** | nothing numeric | any comparison to **0.6135** |

`REPORT.md` honesty line is adequate. `BREAKTHROUGH_INTERIM.md` title + unqualified `Val persistence: supported` beside Tier B≪Tier A is **not** adequate.

---

## 7. Risk list — ways to falsely claim breakthrough

1. **Equating Tier A Δ majors with binding gains** — Read FAIL rate ~39% on audited high-Δ cases (cricket / bird / swapped-attribute pattern).
2. **Citing metric `persistence: supported` as project breakthrough** — protocol explicitly excludes Equal-cat; R5 Read incomplete.
3. **Pooling val into the 5000 counter** — progress bar looks closer to goal than labeling-eligible train-only count (**~1128**).
4. **Ignoring texture_val n=5** — aggregate val rate hides missing category.
5. **Promoting amplify N=32 Read PASS** as evidence that campaign N=8 val majors persist visually.
6. **IID bootstrap CI on multi-stream / correlated prompts** — descriptive only; not a hypothesis test for “method works.”
7. **Stale `persistence_report` / interim markdown** — numbers lag live GPU; cherry-picked timestamps.
8. **Substituting local BLIP-rr mean Δ for Equal-cat** — forbidden; `EQUAL_CAT_STAGING.md` correctly keeps `clears_random_0_6135: false`.
9. **Hyperparam fishing on val** (future) — Idea D / shortlist changes conditioned on val Δ without freeze would invalidate transfer.
10. **Manifest 90/15/15 vs full CompBench val** — reporting “assignment val persistence” without disclosing full-file probe would mis-cite sealed split.

---

## 8. Required evidence still missing for goal completion

| Gate | Need | Status |
|------|------|--------|
| Tier A ≥ **5000** labeling-eligible successes | Prefer **train (+gate15) only**; current train≈**1128**, total-with-val≈**1292** | **open** |
| More Tier B | Dense Read on **all val successes** (R5) + stratified train majors; target ≫17 | **open** |
| Category-balanced val | Especially **texture_val** coverage ≫5 before “val persists” across CompBench cats | **open** |
| Equal-cat **> 0.6135** | Official Disentangled BLIP-VQA Color/Shape/Texture mean via `src/equal_cat_blip_vqa_followon.py` (GPU) | **blocked / not run** |
| Noun Read gates (bird/tin/volcano) | Campaign N=8 bird still FAIL; amplify PASS ≠ campaign pass | **open** |
| Counter hygiene | `successes_toward_5000` excludes val/test; `labeling_eligible` on rows | **open** |

Prefer Equal-cat clearance ≥ **0.6435** (random+0.03) when scoring; teacher ref **0.7427**.

---

## 9. Reproduction (read-only)

```bash
# Do not stop the campaign process.
python - <<'PY'
import json
from pathlib import Path
from collections import Counter
OUT=Path('artifacts/reports/massive_clear_feat_5k_2026-12-03')
rows=[json.loads(l) for l in OUT.joinpath('ledger.jsonl').read_text().splitlines() if l.strip()]
for split in ('train','val'):
    sub=[r for r in rows if r['split']==split]
    s=sum(1 for r in sub if r.get('success'))
    m=sum(1 for r in sub if r.get('major_improvement'))
    print(split, len(sub), s, m, m/len(sub))
audit=json.loads((OUT/'read_audit_majors_2026-12-03.json').read_text())
print(Counter(a['verdict'] for a in audit['audits']))
PY
# Optional refresh (writes eval/ only):
# python src/massive_clear_feat_eval_persist.py
```

---

## 10. Pass / fail — reporting overclaim

**FAIL — current reporting overclaims.**

- **Supported to say:** Tier A BLIP-rr major_rate on CompBench val (~0.28) matches train (~0.29) at n_val=390; dataset is stock CompBench + multi-stream; Equal-cat still open.
- **Not supported to say / imply:** breakthrough; Read-validated val persistence; texture transfer; progress that treats val labels as 5k quota; anything vs **0.6135**.

Primary remediation before stronger language: (1) exclude val from 5k counter, (2) finish texture_val + R5 Read on val successes, (3) keep Equal-cat claims sealed until official score exists.
