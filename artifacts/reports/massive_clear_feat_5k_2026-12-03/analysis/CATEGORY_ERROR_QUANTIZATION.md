# Category / cluster error quantization

Generated: `2026-12-03T19:54:43.670760+00:00` · `not_equal_cat_blip`

## By category (Tier A)

| category | attempts | succ_rate | major_rate | err_rate | meanΔ | train_succ | val_succ | val−train |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| color | 1980 | 0.442 | 0.297 | 0.075 | 0.221 | 0.490 | 0.421 | -0.068 |
| shape | 1485 | 0.416 | 0.264 | 0.093 | 0.175 | 0.454 | 0.529 | +0.075 |
| texture | 1469 | 0.477 | 0.273 | 0.014 | 0.181 | 0.484 | 0.490 | +0.006 |

## Worst clusters (n≥30 attempts)

| cluster | attempts | succ_rate | major_rate | meanΔ |
|---|---:|---:|---:|---:|
| `color_other` | 87 | 0.207 | 0.092 | 0.102 |
| `color_sentence_like` | 344 | 0.317 | 0.209 | 0.198 |
| `shape_two_slot_np` | 387 | 0.401 | 0.253 | 0.183 |
| `shape_fine_geometry` | 1095 | 0.422 | 0.268 | 0.172 |
| `color_two_slot_np` | 1227 | 0.469 | 0.317 | 0.219 |
| `texture_material` | 1469 | 0.477 | 0.273 | 0.181 |
| `color_rare_noun` | 322 | 0.540 | 0.373 | 0.264 |

## Best clusters (n≥30)

| cluster | attempts | succ_rate | major_rate |
|---|---:|---:|---:|
| `color_rare_noun` | 322 | 0.540 | 0.373 |
| `texture_material` | 1469 | 0.477 | 0.273 |
| `color_two_slot_np` | 1227 | 0.469 | 0.317 |
| `shape_fine_geometry` | 1095 | 0.422 | 0.268 |
| `shape_two_slot_np` | 387 | 0.401 | 0.253 |
| `color_sentence_like` | 344 | 0.317 | 0.209 |
| `color_other` | 87 | 0.207 | 0.092 |

## Tier B Read by category

```json
{
  "color": {
    "PASS": 31,
    "FAIL-CLOSED": 20,
    "SOFT-PASS": 19
  },
  "shape": {
    "FAIL-CLOSED": 30,
    "PASS": 5,
    "SOFT-PASS": 6
  },
  "texture": {
    "PASS": 7,
    "SOFT-PASS": 2,
    "FAIL-CLOSED": 1
  }
}
```

## Tier B Read by cluster

| cluster | PASS | SOFT-PASS | FAIL-CLOSED | P+S rate |
|---|---:|---:|---:|---:|
| `shape_fine_geometry` | 3 | 6 | 20 | 0.31 |
| `color_rare_noun` | 12 | 5 | 11 | 0.61 |
| `shape_two_slot_np` | 2 | 0 | 10 | 0.17 |
| `color_two_slot_np` | 11 | 9 | 5 | 0.80 |
| `color_sentence_like` | 7 | 5 | 4 | 0.75 |
| `texture_material` | 7 | 2 | 1 | 0.90 |
| `color_other` | 1 | 0 | 0 | 1.00 |

## Optimize next (aligned to agents)
1. Worst clusters → H1 N=32 / H2 shortlist (rare noun + fine geometry).
2. Shape fine geometry → H5 Idea B overlay after H1.
3. Color transfer gap → H4 parser re-queue after natural restart.
4. Do not claim Equal-cat from these rates.
