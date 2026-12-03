# Category / cluster error quantization

Generated: `2026-12-03T14:03:36.601426+00:00` · `not_equal_cat_blip`

## By category (Tier A)

| category | attempts | succ_rate | major_rate | err_rate | meanΔ | train_succ | val_succ | val−train |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| color | 1826 | 0.436 | 0.293 | 0.081 | 0.217 | 0.485 | 0.423 | -0.062 |
| shape | 1125 | 0.452 | 0.287 | 0.000 | 0.176 | 0.446 | 0.529 | +0.083 |
| texture | 769 | 0.488 | 0.283 | 0.026 | 0.186 | 0.501 | 0.490 | -0.012 |

## Worst clusters (n≥30 attempts)

| cluster | attempts | succ_rate | major_rate | meanΔ |
|---|---:|---:|---:|---:|
| `color_other` | 80 | 0.188 | 0.100 | 0.110 |
| `color_sentence_like` | 330 | 0.315 | 0.206 | 0.195 |
| `shape_two_slot_np` | 311 | 0.412 | 0.267 | 0.188 |
| `color_two_slot_np` | 1132 | 0.467 | 0.316 | 0.216 |
| `shape_fine_geometry` | 812 | 0.469 | 0.296 | 0.171 |
| `texture_material` | 769 | 0.488 | 0.283 | 0.186 |
| `color_rare_noun` | 284 | 0.525 | 0.356 | 0.252 |

## Best clusters (n≥30)

| cluster | attempts | succ_rate | major_rate |
|---|---:|---:|---:|
| `color_rare_noun` | 284 | 0.525 | 0.356 |
| `texture_material` | 769 | 0.488 | 0.283 |
| `shape_fine_geometry` | 812 | 0.469 | 0.296 |
| `color_two_slot_np` | 1132 | 0.467 | 0.316 |
| `shape_two_slot_np` | 311 | 0.412 | 0.267 |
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

## Optimize next (aligned to agents)
1. Worst clusters → H1 N=32 / H2 shortlist (rare noun + fine geometry).
2. Shape fine geometry → H5 Idea B overlay after H1.
3. Color transfer gap → H4 parser re-queue after natural restart.
4. Do not claim Equal-cat from these rates.
