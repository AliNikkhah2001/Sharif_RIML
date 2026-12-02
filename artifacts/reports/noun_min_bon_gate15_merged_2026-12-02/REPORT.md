# Merged noun-min BoN across gate prompts

- Prompts: **15**
- Frac noun-min > identity: **1.00**
- Mean Δ noun-min: **+0.0318**
- Not Equal-cat BLIP; goal bar **0.6135** unchanged.

| prompt_id | id noun-min | BoN noun-min | Δ |
|-----------|------------:|-------------:|--:|
| color_val:12 | 0.268 | 0.273 | +0.005 |
| color_val:134 | 0.287 | 0.291 | +0.005 |
| color_val:136 | 0.171 | 0.245 | +0.074 |
| color_val:193 | 0.244 | 0.255 | +0.011 |
| color_val:281 | 0.257 | 0.277 | +0.021 |
| shape_val:181 | 0.267 | 0.301 | +0.035 |
| shape_val:297 | 0.207 | 0.250 | +0.042 |
| shape_val:83 | 0.243 | 0.276 | +0.033 |
| shape_val:91 | 0.215 | 0.227 | +0.012 |
| shape_val:96 | 0.153 | 0.170 | +0.017 |
| texture_val:132 | 0.207 | 0.248 | +0.041 |
| texture_val:15 | 0.164 | 0.238 | +0.074 |
| texture_val:207 | 0.211 | 0.242 | +0.031 |
| texture_val:30 | 0.265 | 0.293 | +0.027 |
| texture_val:72 | 0.210 | 0.258 | +0.048 |

## Spot-check Reads (high Δ)

- `texture_val:15` (Δ noun-min **+0.074**): identity vs noun-min best — wallet/window separation (see samples under `noun_min_bon_all_gate_2026-12-02/`).
- `shape_val:297` (Δ **+0.042**): elephant/mouse — inspect `shape_val_297_nounmin_best.png` vs `*_k00.png`.
- Required nouns (prior): bird recovery, clearer tin, conical volcano — `noun_min_bon_gate_nouns_2026-12-02/REPORT.md`.

Equal-cat BLIP still **not** run; bar **0.6135** unmet.

