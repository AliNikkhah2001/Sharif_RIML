# N=32 amplify campaign (local probe — not Equal-cat)

- n=15, mean Δ **+0.360** (gate-15 complete)

| name | prompt_id | Δ | Read note |
|---|---|---:|---|
| bird | `color_val:136` | +0.8680 | clear blue bear + brown birds |
| tin | `shape_val:83` | +0.5067 | clear square tin + round cookie |
| volcano | `shape_val:181` | +0.3529 | FAIL-CLOSED — pyramidal peaks |
| wallet | `texture_val:15` | +0.4342 | partial; ID-window risk |
| book_vase | `color_val:134` | +0.3560 | partial; yellow often on vase not book |
| container_jar | `texture_val:30` | +0.2486 | strong dual-container lift (prior clear feat) |
| tire_bottle | `texture_val:72` | +0.5986 | clear tire + bottle recovery |
| tire_rug | `texture_val:132` | +0.3722 | tire + fluffy rug |
| elephant_mouse | `shape_val:297` | +0.5910 | partial rodent; anatomy imperfect |
| bear_book | `color_val:12` | +0.0610 | red bear + brown book |
| leaf_butterfly | `color_val:193` | -0.0103 | identity already high; gate-15 was slight negative |
| tiger_kitten | `shape_val:91` | +0.0854 | size binding tiger/kitten |
| bracelet_jacket | `texture_val:207` | +0.0058 | flat — identity already high BLIP slots (~0.95+); N=32 no lift |
| elephant_cricket | `shape_val:96` | +0.7549 | **FAIL-CLOSED Read** — BLIP↑ but no clear insect (N=16 was +0.779 metric-only) |
| stoplights | `color_val:281` | +0.1804 | moderate lift; matches N=16 (~+0.18); yellow/snow already partly in pool |

### Batch follow-ups (aug-prompt / decomp)

- Cricket / jar / wallet **aug-prompt**: fail-closed (see `read_gallery_clear_vs_fail_2026-12-02/`).
- Mouse aug-prompt: **partial** only.
- Attr-decompose: elephant/mouse `mouse_present` **0.10→0.82**; tire/rug `rug_present` **0.38→0.97**.
