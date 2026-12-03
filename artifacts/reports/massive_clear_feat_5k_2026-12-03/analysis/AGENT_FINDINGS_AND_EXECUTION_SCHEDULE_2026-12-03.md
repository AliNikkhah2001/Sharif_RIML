# Agent findings → strict execution schedule

**Pinned to:** [Researcher](466f8221-3799-4ea5-b64f-7145aa531a12) H1–H5, [ML Engineer](15fcc0a8-6da1-48e1-a5a0-c54fd827a0b7) A1/B1/T1, [Evaluator](eb9f5e8d-93c8-4b29-bcfd-d4cd926424b6) scorecard.  
**Hard constraint (all three):** do **not** stop/preempt live Idea A (`streams≤6`, N=8, shortlist=4) to A/B mid-run.  
**Metric class:** Tier A BLIP-rr + Tier B Read only. **`not_equal_cat_blip`**. Never treat results as sealed Equal-cat **0.6135**.

---

## 1. What each agent found (digest)

### Researcher — why + falsifiable H1–H5
| Pattern | Evidence |
|---------|----------|
| Separable two-slot NPs win | High-Δ Read PASS majors |
| Identity ceiling dominates fails | `best_equals_identity` ~681 |
| Metric–Read gap | High product on wrong nouns/geometry |
| Color soft transfer | val−train success **−5.0 pp** |
| Priority | **H3 → H4 → H1 → H2 → H5** |

### ML Engineer — knobs to run
| Job | When | Exact knobs | Assess improvement by |
|-----|------|-------------|------------------------|
| Main A | **now** | N=8 sl=4 streams≤6 | train quota → 5000 |
| A1 bird N=32 | flock free | N=32 sl=8 streams=1 Idea A | Read PASS+SOFT lift ≥5 ids vs N=8 |
| A2 shortlist | after A1 | same ids sl=4 vs 8 | Read noun-presence +≥15 pp |
| B1 volcano | after A1 | Idea B N=32 sl=8 overlay | Δ>0 + Read volcano; kill wrong-object |
| T1 texture | after B1 | 6 identity-tied ids N=32 | ≥2/6 Read PASS/SOFT |
| CPU H3/H4/Read | **now** | offline / parser / queue | see below |

### Evaluator — ACTIVE GOAL still FAIL
| Req | Verdict | Implication for schedule |
|-----|---------|--------------------------|
| 5k train quota | FAIL (~24%) | Keep Idea A running |
| Distinct majors | PARTIAL | Grow Tier B Reads |
| Val persistence | PARTIAL (Tier A OK) | Do not claim Equal-cat persistence |
| Push/report | PASS | Continue push script |
| Equal-cat >0.6135 | FAIL | Staging only until Kaggle ~2026-12-05 |

---

## 2. Status of each hypothesis (strict)

| Hyp | Agent ask | Status now | Next run |
|-----|-----------|------------|----------|
| **H3** min-slot | Offline re-rank FAIL-CLOSED majors | **Partial done** (`H3_OFFLINE_MINSLOT_DIAGNOSTIC`): on FAIL-CLOSED highs **min≈product** → unbalanced-product story **not supported**. Full candidate re-rank **blocked** until `shortlist_scores.json` accumulates (code in source; live PID old until natural restart). | After restart/idle outs: paired Read on product vs min disagree set (≥20 ids) |
| **H4** parser | Cover 144 `cannot_derive_slots`; re-queue errors | **Source coverage 109/111 (98.2%)** (`H4_DERIVE_SLOTS_COVERAGE_*.json`). Live PID still old code — **do not force restart**. | On **natural** restart/watchdog: re-queue errored keys; measure color error_rate ↓ and val−train gap shrink ≥2 pp |
| **H1** N=32 | ≥15 hard ids; N=8 vs N=32; Read endpoint | Panel ready: `H1_N32_PANEL_*.json` (15 ids). **GPU blocked** while flock held. | `scripts/run_agent_idle_probes.sh` waits for flock; then A1 |
| **H2** shortlist | Arms sl=4 vs 8 (vs BLIP-all if time) | Scheduled **paired with H1** on same panel | After A1: second pass `--shortlist 4` into tagged out |
| **H5** Idea B | ≤10 shape ids; overlay gen / score original | Volcano cmd in `GPU_IDLE_QUEUE.md` | After A1 |

---

## 3. Execution schedule (do not reorder past agent priority without cause)

### Phase 0 — NOW (CPU; Idea A keeps CUDA)
1. Keep Idea A + push + Tier B Read queue (Evaluator B2/B3).
2. H3: accept interim diagnostic; wait for shortlist score files before full re-rank.
3. H4: coverage artifact written; wait natural restart for re-queue measurement.
4. H1 panel frozen in `analysis/H1_N32_PANEL_2026-12-03.json`.

### Phase 1 — WHEN armed (quota≥5000 **or** `touch /tmp/riml_allow_idle_probes` after pausing A/watchdog)
`scripts/run_agent_idle_probes.sh wait-a1` is already running; it **will not** steal the watchdog’s 15s restart gap.  
Run **exactly** ML A1 then Researcher falsify criteria:

```bash
# from repo root — also via scripts/run_agent_idle_probes.sh a1
PANEL=$(python3 -c "import json; print(json.load(open('artifacts/reports/massive_clear_feat_5k_2026-12-03/analysis/H1_N32_PANEL_2026-12-03.json'))['prompt_ids_csv'])")
flock -n /tmp/riml_massive_clear_feat.lock \
  .venv/bin/python -u src/massive_clear_feat_campaign.py \
  --split all --streams 1 --n 32 --shortlist 8 --idea A \
  --prompt-ids "$PANEL" \
  --blip-device cpu --device cuda --target-successes 9999 \
  --out artifacts/reports/massive_clear_feat_5k_2026-12-03/amplify_n32/READ_FAILCLOSED_WAVE
```

**Assess H1 improvement (Researcher falsify):**
- Read PASS+SOFT(N=32) vs PASS+SOFT(N=8) on same 15 ids.
- Kill / falsify if N32 Read ≤ N8 **and** Tier-A major_rate lift < 0.10 (or mean Δ lift < 0.05).
- ML SUCCESS overlay: ≥5 of bird/mouse/cake set improve; `:136` stays PASS; `:135` flips.

### Phase 2 — H2 on same panel
- Arm A: `--shortlist 4` → `…/amplify_n32/SHORTLIST4/`
- Arm B: already sl=8 from Phase 1
- Endpoint: Read noun-presence ≥15 pp lift on ≥12 ids (Researcher); else falsify.

### Phase 3 — H5 volcano (ML B1)
```bash
flock -n /tmp/riml_massive_clear_feat.lock \
  .venv/bin/python -u src/massive_clear_feat_campaign.py \
  --split val --streams 1 --n 32 --shortlist 8 --idea B \
  --prompt-ids "shape_val:181,shape_val:8,shape_val:14" \
  --overlay-json artifacts/reports/massive_clear_feat_5k_2026-12-03/configs/attribute_slots_overlay.json \
  --blip-device cpu --device cuda --target-successes 9999 \
  --out artifacts/reports/massive_clear_feat_5k_2026-12-03/ideaB_volcano_overlay
```
**Kill:** metric↑ + wrong-object Read (cricket-style).

### Phase 4 — Optional T1 texture (ML)
Ids from `GPU_IDLE_QUEUE.md` §4; SUCCESS ≥2/6 Read PASS/SOFT.

### Phase 5 — Equal-cat (Evaluator blocker B1)
Only after Kaggle GPU (~2026-12-05) + noun Read bird/tin/volcano. Not a success metric for H1–H5.

---

## 4. Improvement assessment template (fill after each phase)

| Phase | Hyp | n_ids | N8 Read P+S | N32 Read P+S | TierA major_rate Δ | Verdict | Notes |
|-------|-----|------:|------------:|-------------:|-------------------:|---------|-------|
| 1 | H1 | 15 | | | | pass/falsify | |
| 2 | H2 | ≥12 | sl4 noun% | sl8 noun% | — | pass/falsify | |
| 3 | H5 | ≤10 | A Read | B Read | — | pass/kill | |
| 0 | H3 | FAIL-CLOSED | — | — | — | interim: min≈prod | full TBD |
| 0 | H4 | 111 | — | — | — | source 98.2% cover | measure post-restart |

Write results to `analysis/IMPROVEMENT_ASSESSMENT_<phase>_YYYY-MM-DD.md` with `not_equal_cat_blip: true`.

---

## 5. What we will *not* do (agent non-hypotheses)
- Stop live Idea A to run A1/B1 early.
- Author new CompBench prompts.
- Claim Equal-cat from Tier A rates.
- Restart MSE / HyperNoise / IR-only TTO.
- Force campaign restart solely to load H4 parser (ML explicit).
