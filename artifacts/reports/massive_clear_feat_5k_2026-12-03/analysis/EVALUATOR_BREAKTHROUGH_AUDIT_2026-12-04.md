# Evaluator breakthrough audit — 2026-12-04

**Auditor:** Evaluator subagent (fail-closed)  
**Scope:** Whether current artifacts justify a **breakthrough** claim vs (1) identity, (2) supervised M1/M2 on sealed Equal-cat, or (3) random Equal-cat **0.6135**.  
**Inputs reviewed:** `clear_feat_clean_gallery_2026-12-03` README + `manifest.json`; `massive_clear_feat_5k_2026-12-03/GOAL_STATUS.md`; `VAL_PERSISTENCE_AUDIT_2026-12-04.md`; `reports/results/clear_feat_massive_campaign_2026-12-03.tex`; `artifacts/kaggle_vqa_v9_primary/vqa_summary.json`; secondary: `CATEGORY_ERROR_QUANTIZATION.md`, `EQUAL_CAT_STAGING.md`, `eval/persistence_report.json`.

---

## Executive verdict

| Claim class | Verdict | Severity |
|-------------|---------|----------|
| **Breakthrough** vs random Equal-cat **0.6135** | **REJECT** — no sealed Equal-cat mean for clear-feat / BoN path | Blocker |
| **Breakthrough** vs M1/M2 Equal-cat (**0.5890** / **0.5881**) | **REJECT** — no comparable Equal-cat score; different method (inference search vs amortized mapper) | Blocker |
| **Program goal met** (durable gate) | **REJECT** — `GOAL_STATUS.md`: Equal-cat **NOT MET**; Kaggle quota **403** | Blocker |
| **Narrow:** local BLIP slot-product + Read vs **same-prompt identity seed** | **CONDITIONAL SUPPORT** — positive on many color two-slot cases; mixed shape; metric–Read gap documented | Non-blocker (scoped only) |
| **Train latent-MSE mappers beat identity on eval VQA** | **FALSIFIED** (prior `vqav9`; unchanged by clear-feat campaign) | — |

**Bottom line:** No artifact supports labeling the clear-feat campaign a **breakthrough** on the primary promotion metrics. Evidence supports a **narrow, honestly fenced** claim: inference-time SD-Turbo×N + CLIP shortlist + **local** BLIP slot-product can lift binding proxies and agent Read on **selected** prompts—especially color two-slot NPs—relative to the identity seed on that prompt. That is **not** transferable to Equal-cat without a 180-image official pathway run.

---

## Metric fence (non-negotiable)

All clear-feat ledger, gallery, and campaign rows carry `not_equal_cat_blip: true`.

- **Tier A:** BLIP slot-product rerank vs identity on the **same** prompt/stream (`delta_blip_vs_identity`, success gates `delta_min` / `slot_min`).
- **Tier B:** Agent Read (PASS / SOFT-PASS / FAIL-CLOSED) on audited subsets—not full CompBench coverage.
- **Sealed Equal-cat:** Mean of Color, Shape, Texture category means on held-out prompts via official Disentangled BLIP-VQA protocol (`equal_cat_blip_vqa_followon/plan.json`); promote only if mean **> 0.6135** with visual inspection.

Tier A ≠ Tier B ≠ Equal-cat. Campaign rates must not be read as **0.6135** comparisons (`PROMPT_CLUSTER_PERFORMANCE.json` disclosure).

---

## Evidence map

### A. Local BLIP + Read vs identity (same prompt)

**Supporting:**

- Gallery README + `manifest.json`: fence explicitly allows “local BLIP slot-product vs identity lifts” and Read PASS/SOFT on curated rows (`n_samples=18`: PASS 8, SOFT 4, FAIL-CLOSED 6).
- LaTeX / report-body snapshots: Gate-15 BLIP-rr mean **Δ +0.362** vs identity (**14/15** positive); H1 hard panel Read **1/15 → 9/15** PASS+SOFT when **N=8→32** (`clear_feat_massive_campaign_2026-12-03.tex`).
- Campaign ledger (~5k attempts): Tier A **attempt success** train **0.443** / val **0.428** (`VAL_PERSISTENCE_AUDIT_2026-12-04.md`); category mean Δ color **0.219**, shape **0.176**, texture **0.181** (`CATEGORY_ERROR_QUANTIZATION.md`).
- Val persistence: **supported** for attempt-success parity train/val—not for generalization to Equal-cat.

**Threatening / limiting:**

- Gallery is **curated**, not a random sample of successes; six curated rows are FAIL-CLOSED despite **Δ ≥ 0.50–0.96** (metric–Read gap, especially shape).
- Tier B on audited subset: shape **FAIL-CLOSED 27** vs PASS 6; overall P+S rate on `shape_fine_geometry` **0.33**.
- Success definition is **conditional** on beating identity under local product + thresholds—not population mean over all prompts/seeds.
- `vqa_summary.json` documents **compatibility-adapted** BLIP-VQA for **random/teacher/M1/M2 mappers only**—not clear-feat outputs.

**Auditor judgment (A):** **Partial support** for “beats identity on local BLIP+Read” on **many** (not all) prompts, strongest on color two-slot. **Insufficient** for a global “beats identity” claim without pre-registered prompt-set means and Read coverage.

### B. Beat M1/M2 on sealed Equal-cat

**Audited mapper baselines** (`report-body.tex`, `vqav9`): random **0.6135**, M1 **0.5890**, M2 **0.5881**, teacher **0.7427**.  
`vqa_summary.json` (180×4 methods, per-category official_mean) is consistent with M1/M2 **at or below** random on shape/texture; color M1/M2 **~0.69** vs random **~0.70**—still not above random on equal-cat aggregate cited in report.

**Clear-feat:** **Zero** rows scoring the BoN/BLIP-rerank pipeline through the sealed Equal-cat aggregator. `EQUAL_CAT_STAGING.md`: dry-run OK; **no** 180 PNGs scored.

**Auditor judgment (B):** **REJECT.** Cannot claim beating M1/M2 on Equal-cat; no measured Equal-cat for clear-feat; methodological mismatch (search vs learned mapper) even if a score appeared.

### C. Beat random Equal-cat 0.6135

**`GOAL_STATUS.md`:** “Equal-cat > 0.6135: **NOT MET**. Dry-run plan OK; Kaggle primary accelerator quota API **403**. **No sealed score.**”

**Auditor judgment (C):** **REJECT.** Primary project gate unmet; no contradicting artifact.

### D. What evidence would complete the goal?

Per `EQUAL_CAT_STAGING.md`, `equal_cat_blip_vqa_followon/plan.json`, and LaTeX Phases A–D:

1. **Phase A:** Short ReNO / binding gate with noun **Read** on critical prompts (e.g. bird `color_val:136`, tin `shape_val:83`, volcano `shape_val:181`).
2. **GPU-authorized generation:** 180 held-out images (12 seeds × 15 prompts × 3 categories) for the **promoted** method (clear-feat policy frozen: N, shortlist, Idea A/B rules).
3. **Official scoring:** Disentangled BLIP-VQA per category → equal-category mean; **mean > 0.6135** with inspected samples and logged provenance (notebook hash, checkpoint path, `configs/vqa.yaml` handling as in dry-run).
4. **Optional but expected for “breakthrough” narrative:** (a) paired comparison vs **random** and **M1/M2** on the **same** 180 grid; (b) Tier B Read on a pre-declared panel; (c) uncertainty / bootstrap on prompt-level units per `report-body.tex`—not cherry-picked gallery alone.
5. **Amortization path (separate):** If the research claim is **learned** noise mapping, mapper retrain + repeat Equal-cat—not inference-only BoN.

Until (2)+(3) exist, **fail closed** on promotion.

---

## Validity threats (prioritized)

| ID | Threat | Evidence | Mitigation |
|----|--------|----------|------------|
| T1 | Metric substitution | Tier A product ≠ Equal-cat BLIP-VQA | Run sealed 180 grid |
| T2 | Cherry-picking | Gallery n=18 from ~2.3k successes | Pre-register eval set; report full-panel stats |
| T3 | Metric–Read divergence | manifest FAIL-CLOSED with high Δ | Do not promote on Tier A alone |
| T4 | Train-heavy campaign | 2111/5000 train quota; val majors 130 | Val persistence OK for attempt rate, not VQA |
| T5 | Infra blocker | Kaggle 403 / 0h GPU | Unblocks generation only; does not fake scores |
| T6 | Mapper conflation | vqav9 is M1/M2/random, not BoN | Separate method label in any table |

---

## Reproduction (read-only)

```bash
# Goal gate
grep -E 'Equal-cat|NOT MET' artifacts/reports/massive_clear_feat_5k_2026-12-03/GOAL_STATUS.md

# Gallery fence
python3 -c "import json; m=json.load(open('artifacts/reports/clear_feat_clean_gallery_2026-12-03/manifest.json')); print(m['claim_fence'], m['counts'])"

# Val persistence
cat artifacts/reports/massive_clear_feat_5k_2026-12-03/analysis/VAL_PERSISTENCE_AUDIT_2026-12-04.md

# Mapper Equal-cat baselines (not clear-feat)
python3 -c "import json; s=json.load(open('artifacts/kaggle_vqa_v9_primary/vqa_summary.json')); print(s['limitations'])"
```

---

## Residual uncertainty

- Local BLIP server path and laptop CUDA protocol may deviate from Kaggle sealed environment; `vqa_summary.json` already flags **compatibility-adapted** scoring for mapper runs—clear-feat would inherit the same caveat until replicated on the official eval checkout.
- H1 **9/15** Read lift is a **15-prompt panel**, not CompBench-held-out 180.
- Campaign still running toward 5000 train quota; new successes do not imply Equal-cat lift without scoring.

---

## Short answers (A–D)

**A)** **Partial yes (scoped):** Many prompts show higher **local** BLIP slot-product vs identity and Read PASS/SOFT on curated + panel evidence; **not** a population-level “beat identity” proof; shape/texture and metric–Read gaps remain.

**B)** **No:** No sealed Equal-cat score for clear-feat; audited M1 **0.5890** / M2 **0.5881** remain the mapper reference—unchallenged.

**C)** **No:** `GOAL_STATUS.md` — Equal-cat **NOT MET**; no mean **> 0.6135** artifact.

**D)** **Complete the goal with:** Phase A noun Read gate → GPU 180-image grid under frozen clear-feat policy → official Disentangled BLIP-VQA equal-category mean **> 0.6135** + visual audit + (for breakthrough vs M1/M2) same-grid paired baselines—not gallery Tier A alone.

---

*Written fail-closed. Do not promote clear-feat to “breakthrough” on primary metrics without D.*