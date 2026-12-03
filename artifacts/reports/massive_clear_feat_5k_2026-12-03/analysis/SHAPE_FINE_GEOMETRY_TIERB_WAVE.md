# Shape fine-geometry Tier B Read wave

Generated: `2026-12-03T13:14:00.664661+00:00` · batch `geom_majors_tierb_2026-12-03T13` · `not_equal_cat_blip`

## Result
Inspected **12** high-Δ `shape_fine_geometry` majors (worst-cluster optimize path).

| verdict | n |
|---|---:|
| PASS | 0 |
| SOFT-PASS | 1 (`shape_train:334` cubic dice + cylindrical object) |
| FAIL-CLOSED | 11 |

**PASS+SOFT = 1/12 (8%)** — much worse than overall audited color. Confirms Researcher: fine geometry / glyph-like shape slots are identity-ceiling + metric–Read gap, not capacity alone.

## Failure modes (quantized)
1. **Wrong shape synonym** — conical≠triangular lampshade; circular≠oval rug; organic bookshelf≠triangular.
2. **Object class swap** — necklace suite for brooch+bracelet; round mirror for circular lamp.
3. **Fusion / surreal** — bagel⇄toaster metal; floating knives instead of knife block.
4. **Background geometry counted by metric** — diamond floor tiles ≠ diamond game board.

## Optimize implication (agent order)
- H1/A1 N=32: keep geometry FAIL-CLOSED ids on panel (already includes shape_val:8, shape_train:156).
- H5/B1 Idea B: prioritize twin-geometry + explicit shape tokens (triangular/cylindrical) after H1.
- Do **not** claim overall breakthrough from Tier A shape succ_rate≈0.45.
