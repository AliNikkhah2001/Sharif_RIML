# Merged BLIP-rerank BoN — Phase-A gate coverage (not Equal-cat)

Local Disentangled BLIP **slot-product** after CLIP shortlist. **Not** Equal-cat 180 / **not** 0.6135.

- Prompts: **15**
- Frac Δ>0: **0.93**
- Mean Δ BLIP product: **+0.362**
- Core4 mean (bird/tin/volcano/wallet): **+0.523**

| prompt | id | BLIP-rr | Δ |
|---|---:|---:|---:|
| color_val:136 | 0.000 | 0.868 | +0.868 |
| shape_val:96 | 0.162 | 0.941 | +0.779 |
| texture_val:30 | 0.032 | 0.682 | +0.650 |
| texture_val:72 | 0.392 | 0.975 | +0.583 |
| shape_val:83 | 0.423 | 0.862 | +0.439 |
| texture_val:15 | 0.341 | 0.775 | +0.434 |
| texture_val:132 | 0.567 | 0.939 | +0.372 |
| shape_val:181 | 0.302 | 0.655 | +0.353 |
| color_val:134 | 0.381 | 0.733 | +0.353 |
| shape_val:297 | 0.207 | 0.491 | +0.284 |
| color_val:281 | 0.801 | 0.983 | +0.182 |
| shape_val:91 | 0.894 | 0.981 | +0.086 |
| color_val:12 | 0.833 | 0.894 | +0.061 |
| texture_val:207 | 0.953 | 0.955 | +0.002 |
| color_val:193 | 0.958 | 0.946 | -0.012 |

## Honesty

- Clear visual feats remain bird/bear, book/vase, tin, wallet, volcano, tire/rug, jar (Read as applicable).
- elephant/cricket: large Δ without readable cricket — **metric-only**, fail closed as visual feat.
- leaf/butterfly: slight negative Δ; identity already strong.
- Equal-cat **0.6135** still unmet (GPU 0h until 2026-12-05).
