# H3 offline min-slot diagnostic (CPU)

**Date:** 2026-12-03  
**Hyp:** Researcher H3 — min-slot selection / reject single-slot wins vs product ranking.  
**Constraint:** No CUDA steal; live Idea A untouched. Candidate PNGs mostly deleted after scoring (`disk discipline`); only identity+best scores survive in success `*.json`.

## What we could measure

Re-read stored `best.blip_slots` / `blip_product` on Tier-B **FAIL-CLOSED** majors (n=14 metas).

| prompt_id | product | min(slot) | Δ | note |
|-----------|--------:|----------:|--:|------|
| shape_val:8 | 0.982 | 0.987 | 0.935 | both slots fire |
| shape_train:242 | 0.975 | 0.986 | 0.941 | both slots fire |
| shape_val:14 | 0.974 | 0.979 | 0.899 | both slots fire |
| color_train:671 | 0.971 | 0.982 | 0.945 | both slots fire |
| color_train:98 | 0.960 | 0.975 | 0.957 | both slots fire |
| color_train:273 | 0.935 | 0.943 | 0.909 | both slots fire |
| texture_val:31 | 0.921 | 0.927 | 0.877 | both slots fire |
| color_val:174 | 0.901 | 0.948 | 0.880 | both slots fire |
| color_val:19 | 0.842 | 0.906 | 0.817 | both slots fire |
| color_val:51 | 0.836 | 0.876 | 0.794 | both slots fire |
| color_val:135 | 0.832 | 0.887 | 0.831 | both slots fire |
| color_val:12 | 0.817 | 0.895 | 0.273 | both slots fire |
| color_val:198 | 0.805 | 0.862 | 0.794 | both slots fire |

On this FAIL-CLOSED major panel, **min ≈ product** (gap ≲ 0.06; typically min ≥ product for 2-slot). Product-selected frames are **not** single-slot wins.

## Interim verdict (fail-closed)

- **H3 as “reject unbalanced product majors” does not explain current Read FAIL-CLOSED highs** — BLIP already assigns high yes-prob to *both* slots on wrong semantics (wrong noun / fine geometry / attribute swap).
- Full H3 (re-rank among all N candidates by min-slot) is **blocked** until we keep shortlist scores or PNGs (`--keep-candidates` / idle N=32 regen). Only 2/13 FAIL-CLOSED ids still have leftover `generated/*/k*.png`.
- Prefer next: **H1 N=32** (capacity) + **H2 shortlist** + Tier-B Read; treat H3 as secondary once shortlist scores are retained.

**not_equal_cat_blip:** true. No Equal-cat claim.

## Follow-up engineering (post Idea A or amplify outs)

1. Persist `shortlist_scores.json` per attempt (path, blip_slots, product, min) before PNG unlink.
2. Offline script: argmax product vs argmax min vs argmax min then Δ; paired Read on disagreeing ids.
3. Optional success rule experiment only after (2) shows Read lift on a ≥20-id disagree set.
