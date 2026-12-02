# BLIP-rerank BoN — brown bird + blue bear

N=32 SD-Turbo draws → CLIP noun-product shortlist 8 → Disentangled BLIP slot product pick.

**Not Equal-cat 180 / not 0.6135.**

| Method | k | BLIP brown bird | BLIP blue bear | product |
|--------|--:|----------------:|---------------:|--------:|
| identity | 0 | 0.013 | 0.004 | ~0.000 |
| CLIP noun-min | 17 | (see log) | | |
| **BLIP rerank** | **24** | **0.951** | **0.913** | **0.868** |

Δ BLIP product vs identity: **+0.868**

Read: identity = two brown bears, no bird; BLIP-rr = blue-tinted bear + brown birds (binding recovered; still imperfect anatomy).
