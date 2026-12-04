# Read gallery — clear wins vs fail-closed (2026-12-02)

**Not** Equal-cat BLIP-VQA 0.6135. Local N=32 / aug-prompt grids inspected.  
Strip: `gallery.png`

## What may help (tested)

| Idea | Outcome |
|------|---------|
| Best-of-N + ImageReward | IR↑ often hurts binding (prior) |
| Best-of-N + noun-min CLIP | Small proxy lift; can fix nouns |
| BLIP-rerank N=32 (gate-15) | Mean Δ product **+0.36**; 14/15↑ — **not** Equal-cat |
| Augmented prompts (jar / cricket / wallet / mouse) | Jar/cricket/wallet aug **fail-closed**; mouse aug **partial** |
| Attr-decompose (mouse_present / rug_present) | Mouse **0.10→0.82**; rug **0.38→0.97** — explains compound lifts |

## Clear feats (promote as binding examples)

| Prompt | Evidence | Sample |
|--------|----------|--------|
| tin / cookie | square tin recovered | `…/blip_rerank_tin_n32_2026-12-02/samples/` |
| tire / bottle | bottle presence recovered | `…/blip_rerank_tire_bottle_n32_2026-12-02/samples/` |
| book / vase | yellow moves onto book | `…/blip_rerank_book_vase_n32_2026-12-02/samples/` |
| tire / rug | rug_present **0.38→0.97** (decomp) | `…/blip_rerank_tire_rug_n32_2026-12-02/` + decomp |
| elephant / mouse | mouse_present **0.10→0.82** (decomp); partial Read | `…/blip_rerank_elephant_mouse_n32_2026-12-02/` |

## Fail-closed (do not promote)

| Prompt | Note | Δ / status |
|--------|------|------------|
| cricket N=32 | BLIP↑ but **no clear insect** | Δ **+0.755** metric-only |
| stoplights N=32 | moderate lift; already partly in pool | Δ **+0.180** |
| jar / cricket / wallet **aug-prompt** | glass-only / no insect / ID-window fusion | fail-closed |
| mouse aug-prompt | partial only | not a sealed clear feat |

## Attr-decompose follow-up

| Probe | Identity → BLIP-rr | Note |
|-------|-------------------|------|
| mouse_present | **0.10 → 0.82** | Supports partial mouse recovery |
| rug_present | **0.38 → 0.97** | Supports tire/rug clear binding |

Pack: `artifacts/reports/attr_decompose_pack_2026-12-02/REPORT.md`

## Goal bar

Equal-cat **0.6135** still unmet. Kaggle GPU **0.00h** until **2026-12-05**.
