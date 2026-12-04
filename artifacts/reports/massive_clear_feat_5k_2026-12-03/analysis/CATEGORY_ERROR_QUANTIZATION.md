# Category / cluster error quantization

Generated: `2026-12-04T00:08:28.689444+00:00` · `not_equal_cat_blip`

## By category (Tier A)

| category | attempts | succ_rate | major_rate | err_rate | meanΔ | train_succ | val_succ | val−train |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| color | 2286 | 0.459 | 0.306 | 0.068 | 0.225 | 0.504 | 0.421 | -0.083 |
| shape | 1664 | 0.407 | 0.263 | 0.108 | 0.176 | 0.452 | 0.529 | +0.077 |
| texture | 1469 | 0.477 | 0.273 | 0.014 | 0.181 | 0.484 | 0.490 | +0.006 |

## Worst clusters (n≥30 attempts)

| cluster | attempts | succ_rate | major_rate | meanΔ |
|---|---:|---:|---:|---:|
| `color_other` | 87 | 0.207 | 0.092 | 0.102 |
| `color_sentence_like` | 348 | 0.313 | 0.207 | 0.196 |
| `shape_two_slot_np` | 387 | 0.401 | 0.253 | 0.183 |
| `shape_fine_geometry` | 1274 | 0.410 | 0.266 | 0.173 |
| `texture_material` | 1469 | 0.477 | 0.273 | 0.181 |
| `color_two_slot_np` | 1453 | 0.487 | 0.326 | 0.224 |
| `color_rare_noun` | 398 | 0.540 | 0.364 | 0.259 |

## Best clusters (n≥30)

| cluster | attempts | succ_rate | major_rate |
|---|---:|---:|---:|
| `color_rare_noun` | 398 | 0.540 | 0.364 |
| `color_two_slot_np` | 1453 | 0.487 | 0.326 |
| `texture_material` | 1469 | 0.477 | 0.273 |
| `shape_fine_geometry` | 1274 | 0.410 | 0.266 |
| `shape_two_slot_np` | 387 | 0.401 | 0.253 |
| `color_sentence_like` | 348 | 0.313 | 0.207 |
| `color_other` | 87 | 0.207 | 0.092 |

## Tier B Read by category

```json
{
  "color": {
    "PASS": 44,
    "SOFT-PASS": 29,
    "FAIL-CLOSED": 28
  },
  "shape": {
    "FAIL-CLOSED": 32,
    "PASS": 7,
    "SOFT-PASS": 13
  },
  "texture": {
    "PASS": 11,
    "SOFT-PASS": 5,
    "FAIL-CLOSED": 2
  }
}
```

## Tier B Read by cluster

| cluster | PASS | SOFT-PASS | FAIL-CLOSED | P+S rate |
|---|---:|---:|---:|---:|
| `shape_fine_geometry` | 3 | 10 | 22 | 0.37 |
| `color_two_slot_np` | 19 | 16 | 13 | 0.73 |
| `color_rare_noun` | 16 | 8 | 10 | 0.71 |
| `shape_two_slot_np` | 4 | 3 | 9 | 0.44 |
| `color_sentence_like` | 8 | 5 | 5 | 0.72 |
| `texture_material` | 11 | 5 | 2 | 0.89 |
| `shape_sentence_like` | 0 | 0 | 1 | 0.00 |
| `color_other` | 1 | 0 | 0 | 1.00 |

## Optimize next (aligned to agents)
1. Worst clusters → H1 N=32 / H2 shortlist (rare noun + fine geometry).
2. Shape fine geometry → H5 Idea B overlay after H1.
3. Color transfer gap → H4 parser re-queue after natural restart.
4. Do not claim Equal-cat from these rates.
