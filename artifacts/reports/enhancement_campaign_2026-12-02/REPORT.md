# Enhancement campaign — hypotheses, experiments, clear feat

**Date:** 2026-12-02  
**Goal bar (unchanged):** Equal-cat BLIP-VQA **> 0.6135** (not claimed here).  
**Local context:** short-TTO v3 finished **12/12**; Kaggle GPU still **0h until 2026-12-05**.

---

## 1. What may help now

| ID | Hypothesis | Predicted effect |
|----|------------|------------------|
| H1 | **Best-of-N + ImageReward pick** | Raises IR; may **hurt** binding (same as IR-TTO) |
| H2 | **Best-of-N + global CLIP pick** | Mild prompt match; weak on multi-object binding |
| H3 | **Best-of-N + noun-min CLIP** (min similarity over noun phrases) | Prefer samples where **every** noun is present → better binding |
| H4 | Latent-MSE mappers / longer train | **Rejected** earlier (train↑ val≈id) |
| H5 | Teacher / joint ReNO TTO | Ceiling / Dec5 path |
| H6 | IR-only short TTO (v3) | IR↑; binding often fails — but may partially introduce missing nouns |

Plan file: `artifacts/reports/enhancement_hypotheses_2026-12-02.md`

---

## 2. Measurements

For each method / candidate:

1. **ImageReward** (higher better)
2. **CLIP** full-prompt cosine
3. **noun-min CLIP** = min_i CLIP(image, noun_phrase_i)
4. **Visual Read** (binding / nouns / attributes)
5. **Fail closed** on Equal-cat (no official BLIP this run)

Protocol: SD-Turbo 1-step, MPS, **N=12** (bird_bear) then **N=6** (others), seed `20261202`.

---

## 3. Experiments run

### A. Best-of-N campaign (`src/enhancement_campaign_bon.py`)

Prompts: bird/bear, leaf/butterfly, elephant/mouse, square tin/cookie.  
Artifacts: `samples/*_grid.png`, `bon_summary.json`, `bird_bear_partial.json`.

**Aggregate (3 prompts in `bon_summary.json`; bird_bear logged separately at N=12):**

| Metric | Result |
|--------|--------|
| frac IR pick beats identity IR | **1.0** |
| mean ΔIR (IR pick − id) | **+0.66** |
| frac noun-min pick beats identity noun-min | **1.0** |
| mean Δ noun-min | **+0.025** (small) |

### B. v3 IR-only TTO (already finished)

Mean ΔIR **+0.58** across 12 prompts; `color_val:136` bird/bear **−2.18 → −0.34** (Δ **+1.84**).

### C. Prior latent-MSE MLP (reference)

Train **+64%** vs identity; val **never** improves — not an enhancement path.

---

## 4. Clear feat (visual + metric)

### Bird / bear — **noun-min BoN beats IR BoN**

Prompt: *a brown bird and a blue bear*

| Panel | IR | noun-min | Read |
|-------|---:|---------:|------|
| Identity (k0) | 0.38 | 0.189 | Two bears; birds tiny / non-subjects |
| **BoN-IR (k4)** | **1.43** | 0.194 | Two large bears (brown+blue); birds tiny/anomalous — **IR wins, binding fails** |
| **BoN-nounMin (k1)** | −0.47 | **0.264** | **Large brown bird + bear** — bird is a real co-subject (**clear enhancement**) |
| v3 IR-TTO best | −0.34 (from −2.18) | — | Blue-gray bear + small orange bird on chest — partial bird, wrong color/role |

**Comparison strip:**  
`samples/CLEAR_FEAT_bird_bear_comparison.png`

**Hypothesis verdict:** **H3 supported**, **H1 contradicted for binding** on this prompt. Selecting by noun-min CLIP yields a **clearer bird subject** than maximizing ImageReward, even though IR is much higher for the IR pick.

### Leaf / butterfly

- IR pick (k5): highest IR (**1.57**) but **lowest** noun-min (0.219) — fused / weaker leaf separation.
- noun-min pick (k4): noun-min **0.272**; still some leaf↔wing fusion.
- CLIP pick (k3): strongest full CLIP; greener butterfly vs yellow foliage — often the most balanced of the four.

### Elephant / mouse

All panels fail a true **small mouse** (calf / distorted rodent / mini-elephant). Noun split string was noisy (`small mouse made an unlikely pair`). **No clear method win** here — need cleaner noun phrases + larger N.

### Square tin / cookie

IR pick shows more plausible metal tin + cookies; noun-min does not clearly enforce **square** geometry (CLIP weak on shape). Shape binding needs a better scorer than vanilla CLIP nouns.

---

## 5. What the mismatch means

| Signal | Improves? | Tracks binding? |
|--------|-----------|-----------------|
| ImageReward / BoN-IR | Yes (large) | **No** (often anti-correlated with nouns) |
| noun-min CLIP | Yes (small) | **Sometimes** (bird/bear clear; shape weak) |
| Latent MSE train | Yes | **No** on val |
| Official Equal-cat BLIP | Not run | Target metric |

So: **metric hacking without the right metric does not equal CompBench progress.** Disentangled selection (H3) is a promising *inference* fix while we wait for Dec5 joint ReNO + BLIP.

---

## 6. Follow-on: Phase-A required nouns (N=8) + remaining gate (N=6)

### D. Required nouns (`artifacts/reports/noun_min_bon_gate_nouns_2026-12-02/`)

`--n 8 --no-ir` on bird/bear, square tin, conical volcano: **3/3** improve, mean Δ noun-min **+0.047**.  
Reads: bird recovered; clearer square tin + cookies; more conical volcano vs pyramid-only.  
Details: that folder’s `REPORT.md`.

### E. Remaining 12 gate prompts (`artifacts/reports/noun_min_bon_all_gate_2026-12-02/`)

`--n 6 --no-ir`: **12/12** improve, mean Δ noun-min **+0.0279** (~10.5 min MPS).

**Additional clear feats (inspected):**

| Prompt | Identity fail | Noun-min win | Strip |
|--------|---------------|--------------|-------|
| yellow book + red vase | White books; yellow→second vase | **Yellow book** + red vase | `…/CLEAR_FEAT_yellow_book_red_vase.png` |
| leather wallet + glass window | Wallet only | Wallet + **glass window** | `…/CLEAR_FEAT_wallet_window.png` |
| rubber tire + fluffy rug | Tire / snow fluff | Tire on **fluffy rug** | `…/CLEAR_FEAT_tire_rug.png` |

**Still fail closed:** elephant/mouse (no true mouse despite +0.042 proxy); tiger/kitten (kitten yes, twin-head quality regress); CLIP weak on hard shape.

Together with bird/bear, this is a **repeated sample-level feat class**: noun-min BoN recovers missing nouns / bindings that identity (and previously IR) miss — **not** Equal-cat.

---

## 7. BLIP-rerank BoN — bird/bear + merged 4-prompt clear feat

Sources: `artifacts/reports/blip_rerank_bird_bear_2026-12-02/`, `artifacts/reports/blip_rerank_merged_2026-12-02/`  
Gallery: `artifacts/reports/clear_feat_gallery_2026-12-02/`

Protocol: N draws → CLIP noun-product shortlist → Disentangled BLIP slot-product pick. **Not** Equal-cat 180 / not 0.6135.

### Bird/bear (N=32)

| Method | k | BLIP brown bird | BLIP blue bear | product |
|--------|--:|----------------:|---------------:|--------:|
| identity | 0 | 0.013 | 0.004 | ~**0** |
| CLIP noun-min | 17 | 0.870 | 0.143 | 0.125 |
| **BLIP-rerank** | **24** | **0.951** | **0.913** | **0.868** |

Read: two-bear identity → **blue-bodied bear + brown birds**.

### Merged (4/4↑; summary recovered after path bug)

| prompt | id → BLIP-rr | Δ |
|--------|-------------:|--:|
| bird/bear | ~0 → **0.868** | +0.868 |
| cookie/tin | 0.423 → **0.862** | +0.439 |
| mountain/volcano | 0.302 → **0.655** | +0.353 |
| wallet/window | 0.341 → **0.775** | +0.434 |

Mean Δ product **+0.523**. Save-path bug after BLIP `chdir` fixed for next runs.

## 8. What would amplify next

1. Ship **BLIP-slot rerank** (after CLIP shortlist) on remaining gate nouns / Dec5 multi-seed finals.
2. **Larger N + noun-product** on hard fails (elephant/mouse, cricket, square geometry).
3. **Fix noun extraction** (spaCy noun chunks; strip clauses).
4. **Dec 5:** joint four-reward ReNO gate + official Equal-cat BLIP (+ multi-seed noun-min / BLIP-slot rerank; see `artifacts/gate_dec5_nounmin_rerank_note.md`).
5. Do **not** spend more epochs on latent-MSE MLP/FiLM or IR-only TTO for binding.

---

## 8. Artifacts

| Path | Content |
|------|---------|
| `REPORT.md` | This report |
| `enhancement_hypotheses_2026-12-02.md` | Hypothesis list |
| `bon_summary.json` | Leaf/elephant/tin metrics |
| `bird_bear_partial.json` | Bird/bear N=12 + Reads |
| `samples/*_grid.png` | Method grids |
| `samples/CLEAR_FEAT_bird_bear_comparison.png` | Clear feat strip (IR vs noun-min) |
| `../noun_min_bon_gate_nouns_2026-12-02/` | Required-noun N=8 |
| `../noun_min_bon_all_gate_2026-12-02/` | Remaining 12 + extra CLEAR_FEAT strips |
| `src/enhancement_campaign_bon.py` / `src/noun_min_bon_select.py` | Experiment code |
| `artifacts/short_tto_mps_v3/` | IR-TTO 12/12 reference |

**Equal-cat:** still **unmet**. Campaign + follow-ons show **clear sample-level enhancements** from **noun-min Best-of-N** (vs IR on bird/bear; vs identity on book/vase, wallet/window, tire/rug), plus systematic evidence that IR↑ ≠ binding↑.
