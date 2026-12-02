# Enhancement campaign results — 2026-12-02

**Equal-cat BLIP-VQA > 0.6135:** still **unmet** (GPU gate blocked until 2026-12-05; no official Equal-cat run).  
**Clear local feat (samples + noun-min metrics):** **yes**, for noun-min CLIP Best-of-N vs identity.

## What may help (ranked after evidence)

| ID | Idea | Verdict now |
|----|------|-------------|
| H1a | **Noun-min CLIP Best-of-N** (argmax min_i CLIP(img, slot_i)) | **Clear feat.** 15/15 gate prompts Δnoun-min > 0; mean **+0.0318**. Read-validated binding wins on bird/bear, wallet/window, tin, volcano. |
| H1b | Full-prompt CLIP / ImageReward BoN | Weaker for binding; IR often prefers aesthetics / duplicate nouns (two bears, two wallets). |
| H2 | Joint multi-reward pick among N | Deferred (heavy); Dec5 joint teacher + noun-min *rerank* preferred. |
| H3 | Teacher z\* oracle | Upper bound only; not a method. |
| H4–H5 | kNN / mean Δ transfer | Prior: weak / orthogonal seeds — do not prioritize. |
| H6 | Short joint ReNO TTO | Real Dec5 path; local MPS too slow for full 50-pt×15. |
| H7 | Latent-MSE mappers M1/M2 | **Stop promoting** — settled negative for Equal-cat path. |
| H8 | **Dec5 multi-seed joint + noun-min pick** on REQUIRED_NOUN_IDS | Helpers + plan landed (`required_noun_multiseed_plan`, ~0.24 GPU-h for K=4×3). |

## Measurements used

1. **noun-min CLIP** over `ATTRIBUTE_SLOTS` (primary local binding metric).
2. **noun-product CLIP** (secondary; same BoN script).
3. **Full-prompt CLIP** / optional ImageReward (contrast, not success).
4. **Human Read** of identity vs noun-min PNGs (required for “clear feat”).
5. **Local Disentangled BLIP slot product** (probe script; not Equal-cat 180) — run after BoN frees MPS.
6. **Official Equal-cat** — only after Dec5 GPU joint gate + CUDA BLIP.

## Experiment outcomes

### Noun-min BoN merged (15 gate prompts)

Source: `artifacts/reports/noun_min_bon_gate15_merged_2026-12-02/`

- Frac noun-min > identity: **1.00**
- Mean Δ noun-min: **+0.0318**
- Largest Δ: `color_val:136` **+0.074**, `texture_val:15` **+0.074**, `texture_val:72` **+0.048**, `shape_val:297` **+0.042**

### Read-validated clear feats

| Prompt | Identity failure | Noun-min enhancement |
|--------|------------------|----------------------|
| `color_val:136` brown bird + blue bear | Two brown bears; **no bird** | Bird + bear present; partial blue on bear |
| `texture_val:15` leather wallet + glass window | **Two wallets**; no window | Wallet **and** framed glass window |
| `shape_val:83` round cookie + square tin | Cookies in mixed tins; square tin weak | Clear **square tin** + round cookies |
| `shape_val:181` pyramidal mountain + conical volcano | Two similar pyramids | Distinct **conical** peak / volcano form |

Figures: `reports/figures/noun_min_bon_*` and sample PNGs under the report dirs above.

### Dec5 multi-seed noun-min helpers

- Code: `short_reno_gate_entry.py` → `noun_min_multiseed_noise_seeds`, `pick_argmax_noun_min`, `required_noun_multiseed_plan`
- Plan JSON: `artifacts/gate_nounmin_multiseed_plan_2026-12-02.json` (12 trajectories, ~0.24 h p50)
- Tests: `tests/test_gate_nounmin_multiseed.py` (pass)

### Hard-prompt N=16 (per-prompt; multi-prompt batch OOM’d)

Source: `artifacts/reports/noun_product_bon_hard_2026-12-02/`

- 5/5 noun-min↑; mean Δ noun-min **+0.050** (wallet **+0.096**, bird **+0.081**).

### Local Disentangled BLIP slot product (MPS)

Source: `artifacts/reports/local_blip_slot_probe_2026-12-02/summary.json`  
**Not** Equal-cat 180 / not the 0.6135 claim.

| prompt | id product | noun-min product | Δ |
|--------|----------:|-----------------:|--:|
| color_val:136 | ~0.000 | 0.051 | +0.051 |
| shape_val:83 | 0.423 | 0.862 | +0.439 |
| shape_val:181 | 0.302 | 0.610 | +0.307 |
| texture_val:15 | 0.341 | 0.744 | +0.403 |
| texture_val:132 | 0.567 | 0.909 | +0.342 |

- Frac noun-min wins: **1.00**; mean Δ product **+0.308**
- Bird slot: `brown bird?` yes **0.013 → 0.954**; `blue bear?` still weak (0.053) on the **noun-min** pick.

### BLIP-rerank Best-of-N — bird/bear + merged 4-prompt (clear feat)

**Bird/bear (N=32):** `artifacts/reports/blip_rerank_bird_bear_2026-12-02/`  
Protocol: N draws → CLIP noun-product shortlist → **Disentangled BLIP slot-product** pick. **Not** Equal-cat 180.

| Method | k | BLIP brown bird | BLIP blue bear | product |
|--------|--:|----------------:|---------------:|--------:|
| identity | 0 | 0.013 | 0.004 | ~**0** |
| CLIP noun-min / noun-prod | 17 | 0.870 | 0.143 | 0.125 |
| **BLIP-rerank** | **24** | **0.951** | **0.913** | **0.868** |

Read: identity = two brown bears / **no bird**; BLIP-rr = **blue-bodied bear + brown birds**.

**Merged core 4/4 (recovered after summary path bug):** `artifacts/reports/blip_rerank_merged_2026-12-02/`  
Frac Δ>0 **1.00**; mean Δ BLIP product **+0.523**.

| prompt | id → BLIP-rr | Δ | N / k |
|--------|-------------:|--:|------|
| bird/bear | ~0 → **0.868** | +0.868 | 32 / k24 |
| cookie/tin | 0.423 → **0.862** | +0.439 | 24 / k7 |
| mountain/volcano | 0.302 → **0.655** | +0.353 | 24 / k18 |
| wallet/window | 0.341 → **0.775** | +0.434 | 24 / k20 |

**Full Phase-A gate BLIP-rr (n=15):** `artifacts/reports/blip_rerank_merged_2026-12-02/`  
Frac Δ>0 **0.93** (14/15); mean Δ BLIP product **+0.362**; core4 mean still **+0.523**.

Largest Δ: bird/bear +0.868, cricket +0.779 (**metric-only** / no readable cricket), container/jar +0.650, tire/bottle +0.583, tin +0.439, wallet +0.434, tire/rug +0.372, volcano +0.353, book/vase +0.353.  
Only leaf/butterfly slightly negative (−0.012; identity already 0.958).

**Amplify N=32 elephant/mouse:** `artifacts/reports/blip_rerank_elephant_mouse_n32_2026-12-02/` — BLIP product 0.207→**0.798** (Δ **+0.591**). Read: identity gazelle/calf fail → BLIP-rr **rodent-like** co-subject (partial clear feat; anatomy still imperfect).

### N=32 batch + Read gallery + attr-decompose (2026-12-02 evening)

Sources: `artifacts/reports/n32_amplify_campaign_2026-12-02/REPORT.md`, `artifacts/reports/read_gallery_clear_vs_fail_2026-12-02/`, `artifacts/reports/attr_decompose_pack_2026-12-02/REPORT.md`.

| Batch item | Outcome |
|------------|---------|
| Cricket N=32 | Δ **+0.755** — **Read fail-closed** (no clear insect) |
| Stoplights N=32 | Δ **+0.180** |
| Jar / cricket / wallet aug-prompt | **fail-closed** |
| Mouse aug-prompt | **partial** |
| Clear gallery | tin, tire/bottle, book/vase (promote) |
| mouse_present decomp | **0.10 → 0.82** |
| rug_present decomp | **0.38 → 0.97** |

Gallery strip: `artifacts/reports/read_gallery_clear_vs_fail_2026-12-02/gallery.png`

Save-path bug fixed. Still **not** Equal-cat. GPU **0h** until Dec 5.

### Still blocked

- Official Equal-cat **0.6135** — Kaggle GPU **0.00h** until **2026-12-05T00:00:00**.

## Hypothesis status for the durable goal

Noun-min BoN is a **validated** binding aid. **BLIP-rerank BoN** covers all 15 Phase-A gate prompts (14/15↑, mean Δ **+0.362**; core4 **+0.523**; bird/bear **+0.868**). Extra Read wins include book/vase, tire/bottle (bottle recovered), jar dual-container. Cricket shows metric↑ can be non-visual — always Read. Neither clears Equal-cat alone. Dec5: joint 50-pt ReNO → noun-min / BLIP-slot multi-seed rerank (`gate_blip_slot_multiseed_plan_2026-12-02.json`) → Read → official Equal-cat BLIP.

### Method comparison pack (train + eval side-by-side)

Source: `artifacts/reports/method_comparison_2026-12-02/`

Same-pool identity | CLIP-full | noun-min | BLIP-rr on **9** prompts (6 train CompBench + 3 eval).  
**Headline:** BLIP-rr mean Δ **+0.432**, **8/9↑**; train mean **+0.465**; eval mean **+0.364**.  
Largest train: bench/car **+0.872**, dog/horse **+0.826**. Flat: gloves/teddy (identity already 0.786).  
CLIP-full/noun-min can *hurt* (gloves, car/desk) while BLIP-rr stays best or tied.  
Artifacts: `REPORT.md`, `PROGRESS_OVERVIEW.md`, `samples/*_methods_grid.png`, `figures/method_blip_products.png`, eval archive grids. **Not** Equal-cat.

