# Remaining EQCAT-missing fails after N32 (2026-12-04)

Updated: `2026-12-03T21:40:41.217224+00:00`

| id | Δ | best blip_slots | why Tier-A fail |
|----|--:|-----------------|-----------------|
| texture_val:15 | 0.0 | [0.98, 0.70] | best≡identity (Δ0) |
| texture_val:30 | 0.116 | [0.14, 0.99] | min-slot 0.14 ≪ slot_min 0.55 |
| texture_val:207 | 0.025 | [0.98, 0.98] | Δ below delta_min 0.05 (identity already high) |
| color_val:193 | 0.014 | [0.98, 0.98] | Δ below delta_min (identity already high) |
| shape_val:181 | 0.0 | [0.96, 0.66] | best≡identity; needs Idea B volcano overlay |
| shape_val:297 | 0.275 | [0.99, 0.32] | Δ OK but min-slot 0.32 ≪ 0.55 (mouse weak) |

**Next probes (keep):** Idea B on `shape_val:181` only; optional mouse-emphasizing overlay for `shape_val:297` (narrow).  
**Kill:** lowering global `slot_min` on main 5k bank.  
`not_equal_cat_blip`.
