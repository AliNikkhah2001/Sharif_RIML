# Noun-min BoN on Phase-A gate nouns (N=8, no IR)

**Protocol:** `src/noun_min_bon_select.py --n 8 --no-ir`  
**Prompts:** `color_val:136`, `shape_val:83`, `shape_val:181` (official `ATTRIBUTE_SLOTS`)  
**Not** Equal-cat BLIP-VQA.

## Metrics

| prompt_id | identity noun-min | BoN-nounMin | Δ | pick k |
|-----------|------------------:|------------:|--:|-------:|
| color_val:136 | 0.171 | **0.245** | +0.074 | 6 |
| shape_val:83 | 0.243 | **0.276** | +0.033 | 7 |
| shape_val:181 | 0.267 | **0.301** | +0.035 | 1 |

- **frac noun-min improves:** **3/3**
- **mean Δ noun-min:** **+0.047**
- wall ~**69 min** (MPS, decode-only)

## Visual Read

| Prompt | Identity (k0) | Noun-min best | Verdict |
|--------|---------------|---------------|---------|
| bird/bear | Two brown bears; **no bird** | Bear + **bird** (orange, two-headed artifact) co-subject | **Clear noun recovery** |
| cookie/square tin | Cookies in tins; one square-ish tin | Separate **square-ish closed tin** + open tin + **round cookies** | **Clearer tin/cookie separation** |
| mountain/volcano | Two **pyramids** (no volcano) | Large **conical** peak + smaller cone in front | **More volcano-like** than identity |

## Takeaway

Noun-min CLIP Best-of-N consistently lifts the proxy metric and improves **binding-relevant** pixels on all three Dec5 required nouns vs a single random draw. Complements earlier finding that **IR BoN can anti-correlate** with nouns.

**Equal-cat > 0.6135 still unmet** — next measured bar remains Dec5 joint ReNO + official BLIP.

## Artifacts

- `summary.json`, `samples/*_grid.png`, `samples/*_nounmin_best.png`
