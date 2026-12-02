# Clear-feat gallery (Read-validated)

Identity vs noun-min BoN + **BLIP-rerank** on required/clear prompts. **Not** Equal-cat BLIP-VQA 0.6135.

| Prompt | Identity failure | Enhancement |
|--------|------------------|-------------|
| bird+blue bear | two brown bears, no bird | noun-min: bird; **BLIP-rr N=32 product 0.868** (blue-bodied bear + brown birds) |
| wallet+window | two wallets / wallet-only | noun-min + **BLIP-rr product 0.775** (Δ +0.434) |
| cookie+square tin | weak square tin | noun-min + **BLIP-rr product 0.862** (Δ +0.439) |
| mountain+volcano | two pyramids | noun-min + **BLIP-rr product 0.655** (Δ +0.353) |
| yellow book+red vase | white books; yellow→vase | yellow book + red vase (noun-min) |
| tire+fluffy rug | tire / snow fluff | tire on fluffy rug (noun-min) |

## BLIP-rerank merged (4/4↑)

Source: `artifacts/reports/blip_rerank_merged_2026-12-02/REPORT.md`  
Mean Δ BLIP slot-product **+0.523** (local disentangled probe; **not** Equal-cat 180).

| prompt | id → BLIP-rr | Δ |
|--------|-------------:|--:|
| bird/bear | ~0 → **0.868** | +0.868 |
| cookie/tin | 0.423 → **0.862** | +0.439 |
| mountain/volcano | 0.302 → **0.655** | +0.353 |
| wallet/window | 0.341 → **0.775** | +0.434 |

Bird strip: `bird_blip_rerank_grid.png`. Per-prompt bests under `artifacts/reports/blip_rerank_*_2026-12-02/samples/`.

## Aggregate context

- Gate15 merge mean Δ noun-min **+0.032** (15/15).
- Local BLIP on noun-min picks (earlier probe): 5/5, mean Δ **+0.308**.
- BLIP-**rerank** among N draws: core4 mean Δ **+0.523**; extended n=7 mean ≈ **+0.469** (cricket metric-only — fail closed visually).
- Extra clear feat: yellow book + red vase under BLIP-rr.
- Equal-cat **0.6135** still open; Kaggle GPU **0.00h** until **2026-12-05**.

## Method comparison expansion (2026-12-02)

Side-by-side **identity | CLIP-full | noun-min | BLIP-rr** on train + eval:
`artifacts/reports/method_comparison_2026-12-02/` (`REPORT.md`, `PROGRESS_OVERVIEW.md`).

Fresh **9** prompts: BLIP-rr mean Δ **+0.432**, **8/9↑** (train **+0.465**, eval **+0.364**).

| Prompt | Split | Identity failure | BLIP-rr |
|--------|-------|------------------|--------|
| green bench + red car | train | fused bench-car (0.07) | separated green bench + red cars (0.945, Δ **+0.87**) |
| brown dog + blue horse | train | wrong/missing colors (0.01) | brown dog + blue horse (0.833, Δ **+0.83**) |
| metallic car + wooden desk | train | weak desk binding | BLIP-rr recovers (Δ **+0.40**); CLIP-full collapses |
| bird / wallet / tin | eval | as above | fresh N=8 still ↑; archive N=24–32 stronger on bird |

Grids: `../method_comparison_2026-12-02/samples/*_methods_grid.png`.  
Plots: `../method_comparison_2026-12-02/figures/method_blip_products.png`.  
Still **not** Equal-cat 0.6135.

## N=32 amplify (required nouns)

| Prompt | Prior | N=32 BLIP-rr | Δ |
|--------|------:|-------------:|--:|
| bird/bear | +0.868 (prior) | **0.868** fresh | +0.868 |
| cookie/square tin | N=24 → 0.862 | **0.930** | +0.507 vs id |
| mountain/volcano | N=24 → 0.655 | see n32 pack | |

Sources: `../blip_rerank_bird_bear_n32_fresh_2026-12-02/`, `../blip_rerank_tin_n32_2026-12-02/`. Not Equal-cat.

Volcano N=32 pack: `../blip_rerank_volcano_n32_2026-12-02/`.
