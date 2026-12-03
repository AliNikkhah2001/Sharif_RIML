# Category / cluster error quantization

Generated: `2026-12-03T15:36:19.464710+00:00` · `not_equal_cat_blip`

## By category (Tier A)

| category | attempts | succ_rate | major_rate | err_rate | meanΔ | train_succ | val_succ | val−train |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| color | 1826 | 0.436 | 0.293 | 0.081 | 0.217 | 0.485 | 0.423 | -0.062 |
| shape | 1485 | 0.416 | 0.264 | 0.093 | 0.175 | 0.454 | 0.529 | +0.075 |
| texture | 1000 | 0.489 | 0.282 | 0.020 | 0.187 | 0.499 | 0.490 | -0.010 |

## Worst clusters (n≥30 attempts)

| cluster | attempts | succ_rate | major_rate | meanΔ |
|---|---:|---:|---:|---:|
| `color_other` | 80 | 0.188 | 0.100 | 0.110 |
| `color_sentence_like` | 330 | 0.315 | 0.206 | 0.195 |
| `shape_two_slot_np` | 387 | 0.401 | 0.253 | 0.183 |
| `shape_fine_geometry` | 1095 | 0.422 | 0.268 | 0.172 |
| `color_two_slot_np` | 1132 | 0.467 | 0.316 | 0.216 |
| `texture_material` | 1000 | 0.489 | 0.282 | 0.187 |
| `color_rare_noun` | 284 | 0.525 | 0.356 | 0.252 |

## Best clusters (n≥30)

| cluster | attempts | succ_rate | major_rate |
|---|---:|---:|---:|
| `color_rare_noun` | 284 | 0.525 | 0.356 |
| `texture_material` | 1000 | 0.489 | 0.282 |
| `color_two_slot_np` | 1132 | 0.467 | 0.316 |
| `shape_fine_geometry` | 1095 | 0.422 | 0.268 |
| `shape_two_slot_np` | 387 | 0.401 | 0.253 |
| `color_sentence_like` | 330 | 0.315 | 0.206 |
| `color_other` | 80 | 0.188 | 0.100 |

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
