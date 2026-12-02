# Noun-min BoN on remaining Phase-A gate prompts (N=6, no IR)

**Protocol:** `src/noun_min_bon_select.py --n 6 --no-ir`  
**Prompts:** 12 Phase-A gate prompts excluding the three required-noun IDs already run at N=8  
(`color_val:136`, `shape_val:83`, `shape_val:181` skipped).  
**Not** Equal-cat BLIP-VQA.

## Metrics (`summary.json`)

| Aggregate | Value |
|-----------|------:|
| frac noun-min improves vs identity | **12/12 (1.0)** |
| mean Δ noun-min | **+0.0279** |
| wall | ~**629 s** (~10.5 min MPS) |
| seed | `20261202` |

| prompt_id | id noun-min | BoN-nounMin | Δ | pick k | text |
|-----------|------------:|------------:|--:|-------:|------|
| color_val:12 | 0.268 | 0.273 | +0.005 | 1 | a red bear and a brown book |
| color_val:134 | 0.287 | 0.291 | +0.005 | 2 | a yellow book and a red vase |
| color_val:193 | 0.244 | 0.255 | +0.011 | 4 | a yellow leaf and a green butterfly |
| color_val:281 | 0.257 | 0.277 | +0.021 | 2 | Many stoplights flash yellow… |
| shape_val:297 | 0.207 | 0.250 | +0.042 | 1 | big elephant and small mouse |
| shape_val:91 | 0.215 | 0.227 | +0.012 | 3 | a big tiger and a small kitten |
| shape_val:96 | 0.153 | 0.170 | +0.017 | 3 | a big elephant and a small cricket |
| texture_val:132 | 0.207 | 0.248 | +0.041 | 1 | a rubber tire and a fluffy rug |
| texture_val:15 | 0.164 | 0.238 | +0.074 | 1 | a leather wallet and a glass window |
| texture_val:207 | 0.211 | 0.242 | +0.031 | 4 | a metallic bracelet and a fabric jacket |
| texture_val:30 | 0.265 | 0.293 | +0.027 | 5 | a plastic container and a glass jar |
| texture_val:72 | 0.210 | 0.258 | +0.048 | 2 | a rubber tire and a plastic bottle |

## Visual Read (honest)

### Clear feats (binding / missing-noun recovery)

| Prompt | Identity | Noun-min best | Verdict |
|--------|----------|---------------|---------|
| **yellow book + red vase** | Red vase on **white** books; yellow goes to a second vase | **Yellow book** foreground + red/orange vase | **Clear color-binding feat** |
| **leather wallet + glass window** | Wallet only; **no window** | Wallet + **framed glass / window** | **Clear missing-noun recovery** |
| **rubber tire + fluffy rug** | Tire with snow-like fluff; **no rug** | Tire resting on distinct **fluffy rug** | **Clear missing-noun recovery** |
| yellow leaf + green butterfly | Green on leaf leakage | Cleaner green butterfly on yellow foliage | Mild binding lift |
| red bear + brown book | Extra brown animal | Single redder bear + book | Mild cleanup |

### Mixed / still failing

| Prompt | Note |
|--------|------|
| elephant + mouse | Metric +0.042; small animal still **not a clear mouse** (rodent-ish / badger-like). **Not** a mouse feat. |
| tiger + kitten | Domestic kitten recovered vs tiger-cub identity, but **merged twin tiger heads** — quality regress. |
| elephant + cricket | Still weak second subject; CLIP noun-min lifts without a crisp cricket. |
| square-ish shapes | (covered in required-noun run) CLIP remains weak on geometry. |

## Takeaway

Across the remaining gate prompts, noun-min BoN **always** lifts the proxy and produces **multiple inspected binding wins** (book/vase, wallet/window, tire/rug) that match the bird/bear pattern: **selection by min-noun CLIP recovers missing subjects that identity / aesthetic proxies miss**.

Limits unchanged: proxy ≠ Equal-cat BLIP; size/shape hard cases still fail closed; IR was not used here (`--no-ir`).

**Equal-cat > 0.6135 still unmet.**

## Clear-feat strips

- `samples/CLEAR_FEAT_yellow_book_red_vase.png`
- `samples/CLEAR_FEAT_wallet_window.png`
- `samples/CLEAR_FEAT_tire_rug.png`

## Artifacts

- `summary.json`, `prompts.json`, `run.log`
- `samples/*_grid.png`, `samples/*_nounmin_best.png`
