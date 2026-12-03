# Retarget 2000 + agent-findings evaluation plan

**Changed:** train-quota target **5000 → 2000** (enough for Tier A label bank + agent probes).  
**Live observes:** web `:8765`, TensorBoard `:6006`, CLI monitor — keep running.  
**Honesty:** Tier A BLIP-rr + Tier B Read only. **`not_equal_cat_blip`**. No Equal-cat claim from these runs.

Pinned agent findings:
| Agent | Core finding |
|-------|----------------|
| Researcher | Wins = separable 2-slot NPs; fails = identity ceiling + metric–Read gap; color −5 pp transfer. Order **H3→H4→H1→H2→H5** |
| ML Engineer | Keep A on CUDA until quota; then **A1 N=32/sl=8 → B1 volcano Idea B → H2/T1**; CPU Reads/H3/H4 now |
| Evaluator | ACTIVE GOAL incomplete without sealed Equal-cat; Tier A persistence OK; don’t claim breakthrough |

---

## Phase A — Finish 2000 Idea A (now)

- Watchdog / campaign: `--target-successes 2000`
- Resume from ledger (no wipe)
- Continuous push + category quantization refresh
- Stop when `n_success >= 2000`

## Phase B — Quantize errors / per-category metrics (CPU, parallel)

Script: `src/analyze_clear_feat_category_errors.py` → `analysis/CATEGORY_ERROR_QUANTIZATION.*`

Reports:
- success/major/error rates **by CompBench category** (color/shape/texture)
- train vs val transfer gap per category
- **clusters:** `shape_fine_geometry`, `color_rare_noun`, `*_two_slot_np`, `*_sentence_like`, `texture_material`
- Tier B Read PASS/SOFT/FAIL-CLOSED by category/cluster
- **optimize_priority** = worst clusters with n≥30

Use this to choose which ids get H1/H5 budget (worst first).

## Phase C — Post-2000 evaluation run (agent protocols, strict)

Armed when quota≥2000 via `scripts/run_agent_idle_probes.sh wait-a1`.

| Step | Hyp | Command / artifact | Success / falsify |
|------|-----|--------------------|-------------------|
| C0 | H3 | Already: FAIL-CLOSED min≈prod; need `shortlist_scores` after restart | paired Read on product≠min |
| C0 | H4 | Source cover 98%; measure color error↓ after restart | gap shrink ≥2 pp or falsify |
| C1 | **H1/A1** | N=32 sl=8 on `H1_N32_PANEL` (+ worst geometry/rare-noun from quant) | Read P+S > N8 baseline (1/15); falsify if ≤ and major_rate lift&lt;0.10 |
| C2 | **H2** | same panel sl=4 vs 8 | noun-presence +≥15 pp |
| C3 | **H5/B1** | Idea B volcano + fine-geometry ids | Δ>0 + Read OK; kill wrong-object |
| C4 | T1 | texture identity-tied if still worst | ≥2/6 Read P+S |
| C5 | Optimize | Re-run category quant; show worst-cluster succ_rate ↑ | overall succ/major ↑ without Equal-cat claim |

N=8 baseline for H1 panel: `H1_N8_BASELINE_FOR_ASSESSMENT_2026-12-03.*` (**15/15 majors, 1 Read PASS+SOFT**).

## Phase D — Equal-cat (separate)

Still gated on Kaggle GPU (~2026-12-05) + noun Read. Not a success metric for Phase C.

---

## Assessment template (fill after Phase C)

| Cluster / category | before succ | after succ | Read P+S before | after | verdict |
|--------------------|------------:|-----------:|----------------:|------:|---------|
| shape_fine_geometry | | | | | |
| color_rare_noun | | | | | |
| color (transfer gap) | | | | | |
| overall | | | | | |

## Live progress snapshot (2026-12-03T13:19:54.401288+00:00)

- Quota filling under watchdog `--target-successes 2000`; `wait-a1` armed.
- Category quant refreshed continuously (`CATEGORY_ERROR_QUANTIZATION.*`).
- **Geometry Tier-B wave:** PASS+SOFT **1/12** on `shape_fine_geometry` majors → H5/B1 overlay expanded (`H5_B1_GEOM_OPTIMIZE_PANEL.json`).
- **Sentence-like Tier-B wave:** PASS+SOFT **7/8** when metric major exists; Tier A succ still worst-ish (~0.32) → H4 slots matter for coverage.
- Assessment rows (pre–Phase C interventions):

| Cluster / category | before succ | after succ | Read P+S before | after | verdict |
|--------------------|------------:|-----------:|----------------:|------:|---------|
| shape_fine_geometry | ~0.475 TierA | (pending H1/H5) | 1/12 wave | pending | metric≠Read; optimize via B1 |
| color_sentence_like | ~0.315 TierA | (pending H4) | 7/8 of majors audited | pending | raise TierA coverage |
| color (transfer gap) | val−train ≈ −6pp | pending H4 | — | — | keep measuring |
| overall | quota in progress | — | 66/116 audited | — | no Equal-cat claim |

## Phase C results (2026-12-03T20:22:48.191817+00:00)

| Cluster / category | before | after | Read P+S | verdict |
|---|---|---|---|---|
| shape_fine_geometry | TierA~0.48; Read weak | Idea B TierA 7/7 | 1/6 wave | PARTIAL (volcano) |
| color / rare-noun panel | N8 Read 1/15 | H1 N32 Read **9/15** | 9/15 | H1 SUPPORTED |
| shortlist | sl=8 | sl=4 worse TierA | — | H2 FAIL |
| overall 2k bank | retarget done | 2000/2000 | 80+/137 audited | no Equal-cat claim |

