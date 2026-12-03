# Category / cluster error quantization

Generated: `2026-12-03T21:11:19.247328+00:00` · `not_equal_cat_blip`

## By category (Tier A)

| category | attempts | succ_rate | major_rate | err_rate | meanΔ | train_succ | val_succ | val−train |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| color | 2047 | 0.440 | 0.294 | 0.075 | 0.219 | 0.486 | 0.421 | -0.065 |
| shape | 1664 | 0.407 | 0.263 | 0.108 | 0.176 | 0.452 | 0.529 | +0.077 |
| texture | 1469 | 0.477 | 0.273 | 0.014 | 0.181 | 0.484 | 0.490 | +0.006 |

## Worst clusters (n≥30 attempts)

| cluster | attempts | succ_rate | major_rate | meanΔ |
|---|---:|---:|---:|---:|
| `color_other` | 87 | 0.207 | 0.092 | 0.102 |
| `color_sentence_like` | 348 | 0.313 | 0.207 | 0.196 |
| `shape_two_slot_np` | 387 | 0.401 | 0.253 | 0.183 |
| `shape_fine_geometry` | 1274 | 0.410 | 0.266 | 0.173 |
| `color_two_slot_np` | 1266 | 0.464 | 0.312 | 0.217 |
| `texture_material` | 1469 | 0.477 | 0.273 | 0.181 |
| `color_rare_noun` | 346 | 0.538 | 0.367 | 0.262 |

## Best clusters (n≥30)

| cluster | attempts | succ_rate | major_rate |
|---|---:|---:|---:|
| `color_rare_noun` | 346 | 0.538 | 0.367 |
| `texture_material` | 1469 | 0.477 | 0.273 |
| `color_two_slot_np` | 1266 | 0.464 | 0.312 |
| `shape_fine_geometry` | 1274 | 0.410 | 0.266 |
| `shape_two_slot_np` | 387 | 0.401 | 0.253 |
| `color_sentence_like` | 348 | 0.313 | 0.207 |
| `color_other` | 87 | 0.207 | 0.092 |

## Tier B Read by category

```json
{
  "color": {
    "PASS": 37,
    "SOFT-PASS": 22,
    "FAIL-CLOSED": 17
  },
  "shape": {
    "FAIL-CLOSED": 27,
    "PASS": 6,
    "SOFT-PASS": 10
  },
  "texture": {
    "PASS": 7,
    "SOFT-PASS": 3,
    "FAIL-CLOSED": 1
  }
}
```

## Tier B Read by cluster

| cluster | PASS | SOFT-PASS | FAIL-CLOSED | P+S rate |
|---|---:|---:|---:|---:|
| `shape_fine_geometry` | 3 | 7 | 20 | 0.33 |
| `color_rare_noun` | 16 | 6 | 8 | 0.73 |
| `shape_two_slot_np` | 3 | 3 | 7 | 0.46 |
| `color_two_slot_np` | 13 | 11 | 5 | 0.83 |
| `color_sentence_like` | 7 | 5 | 4 | 0.75 |
| `texture_material` | 7 | 3 | 1 | 0.91 |
| `color_other` | 1 | 0 | 0 | 1.00 |

## Optimize next (aligned to agents)
1. Worst clusters → H1 N=32 / H2 shortlist (rare noun + fine geometry).
2. Shape fine geometry → H5 Idea B overlay after H1.
3. Color transfer gap → H4 parser re-queue after natural restart.
4. Do not claim Equal-cat from these rates.
