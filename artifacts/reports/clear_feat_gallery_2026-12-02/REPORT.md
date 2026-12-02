# Clear-feat gallery (Read-validated)

Identity vs noun-min BoN (+ BLIP-rerank on bird/bear). **Not** Equal-cat BLIP-VQA 0.6135.

| Prompt | Identity failure | Enhancement |
|--------|------------------|-------------|
| bird+blue bear | two brown bears, no bird | noun-min: bird present (+ partial blue); **BLIP-rerank N=32:** blue-bodied bear + brown birds |
| wallet+window | two wallets / wallet-only | wallet + glass window |
| cookie+square tin | weak square tin | clear square tin + cookies |
| mountain+volcano | two pyramids | conical volcano form |
| yellow book+red vase | white books; yellow→vase | yellow book + red vase |
| tire+fluffy rug | tire / snow fluff | tire on fluffy rug |

## BLIP-rerank clear feat (`color_val:136`, N=32)

Source: `artifacts/reports/blip_rerank_bird_bear_2026-12-02/`

| Method | k | BLIP brown bird | BLIP blue bear | product |
|--------|--:|----------------:|---------------:|--------:|
| identity | 0 | 0.013 | 0.004 | ~**0** |
| CLIP noun-min / noun-prod | 17 | 0.870 | 0.143 | 0.125 |
| **BLIP-rerank** | **24** | **0.951** | **0.913** | **0.868** |

Δ BLIP product vs identity: **+0.868**.  
Read: identity = two brown bears / no bird; BLIP-rr = **blue-bodied bear + brown birds** (binding recovered; anatomy still imperfect; extra cub).

Strip: `bird_blip_rerank_grid.png` (also `…/blip_rerank_bird_bear_2026-12-02/samples/compare_grid.png`).

## Aggregate context

- Gate15 merge mean Δ noun-min **+0.032** (15/15).
- Local BLIP slot product on noun-min picks: 5/5 wins, mean Δ **+0.308** (probe; not Equal-cat 180).
- Equal-cat **0.6135** still open; Kaggle GPU **0.00h** until **2026-12-05**.
