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

### BLIP-rerank Best-of-N on bird/bear (N=32) — **clear feat**

Source: `artifacts/reports/blip_rerank_bird_bear_2026-12-02/` (`summary.json`, `REPORT.md`, `samples/compare_grid.png`).  
Protocol: 32 SD-Turbo draws → CLIP noun-product shortlist 8 → **Disentangled BLIP slot-product** pick. **Not** Equal-cat 180.

| Method | k | BLIP brown bird | BLIP blue bear | product |
|--------|--:|----------------:|---------------:|--------:|
| identity | 0 | 0.013 | 0.004 | ~**0** |
| CLIP noun-min / noun-prod | 17 | 0.870 | 0.143 | 0.125 |
| **BLIP-rerank** | **24** | **0.951** | **0.913** | **0.868** |

- Δ BLIP product vs identity: **+0.868**
- Read: identity = two brown bears / **no bird**; BLIP-rr = **blue-bodied bear + brown birds** (binding recovered vs CLIP shortlist’s brown bear + blue-tinged bird). Anatomy still imperfect (extra cub).
- Gallery strip: `artifacts/reports/clear_feat_gallery_2026-12-02/bird_blip_rerank_grid.png`

This upgrades the bird/bear story: CLIP noun-min recovers a bird; **BLIP slot-product selection among draws recovers both slots** on the local disentangled probe.

### Still blocked

- Official Equal-cat **0.6135** — Kaggle GPU **0.00h** until **2026-12-05T00:00:00**.

## Hypothesis status for the durable goal

Noun-min BoN is a **validated** binding aid on Read + CLIP noun-min + local BLIP slot product. **BLIP-rerank BoN** further lifts the hard bird/bear case on the same local BLIP probe (+0.868 product). Neither clears Equal-cat alone. Dec5: joint 50-pt ReNO → noun-min / BLIP-slot multi-seed rerank on required nouns → Read → official Equal-cat BLIP.
