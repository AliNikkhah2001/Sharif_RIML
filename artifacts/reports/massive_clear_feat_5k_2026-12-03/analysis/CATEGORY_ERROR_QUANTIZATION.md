# Category / cluster error quantization

Generated: `2026-12-03T13:09:45.883385+00:00` · `not_equal_cat_blip`

## By category (Tier A)

| category | attempts | succ_rate | major_rate | err_rate | meanΔ | train_succ | val_succ | val−train |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| color | 1807 | 0.439 | 0.294 | 0.079 | 0.217 | 0.487 | 0.423 | -0.064 |
| shape | 833 | 0.455 | 0.286 | 0.000 | 0.173 | 0.447 | 0.529 | +0.083 |
| texture | 768 | 0.488 | 0.284 | 0.026 | 0.186 | 0.502 | 0.490 | -0.012 |

## Worst clusters (n≥30 attempts)

| cluster | attempts | succ_rate | major_rate | meanΔ |
|---|---:|---:|---:|---:|
| `color_other` | 80 | 0.188 | 0.100 | 0.110 |
| `color_sentence_like` | 316 | 0.316 | 0.206 | 0.193 |
| `shape_two_slot_np` | 221 | 0.403 | 0.258 | 0.178 |
| `color_two_slot_np` | 1127 | 0.469 | 0.318 | 0.217 |
| `shape_fine_geometry` | 610 | 0.475 | 0.297 | 0.172 |
| `texture_material` | 768 | 0.488 | 0.284 | 0.186 |
| `color_rare_noun` | 284 | 0.525 | 0.356 | 0.252 |

## Best clusters (n≥30)

| cluster | attempts | succ_rate | major_rate |
|---|---:|---:|---:|
| `color_rare_noun` | 284 | 0.525 | 0.356 |
| `texture_material` | 768 | 0.488 | 0.284 |
| `shape_fine_geometry` | 610 | 0.475 | 0.297 |
| `color_two_slot_np` | 1127 | 0.469 | 0.318 |
| `shape_two_slot_np` | 221 | 0.403 | 0.258 |
| `color_sentence_like` | 316 | 0.316 | 0.206 |
| `color_other` | 80 | 0.188 | 0.100 |

## Tier B Read by category

```json
{
  "color": {
    "PASS": 25,
    "FAIL-CLOSED": 17,
    "SOFT-PASS": 14
  },
  "shape": {
    "FAIL-CLOSED": 19,
    "PASS": 5,
    "SOFT-PASS": 5
  },
  "texture": {
    "PASS": 7,
    "SOFT-PASS": 2,
    "FAIL-CLOSED": 1
  }
}
```

## Optimize next (aligned to agents)
1. Worst clusters → H1 N=32 / H2 shortlist (rare noun + fine geometry).
2. Shape fine geometry → H5 Idea B overlay after H1.
3. Color transfer gap → H4 parser re-queue after natural restart.
4. Do not claim Equal-cat from these rates.
