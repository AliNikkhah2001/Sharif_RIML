# Volcano MPS diag (N=2) — 2026-12-03

**Not Equal-cat.** Noun-gate diagnostic only (`shape_val:181`).

## Metric
- BLIP product identity **0.302** → pick k1 **0.609** (Δ **+0.307**)
- Stall root cause for prior “dead” jobs: HuggingFace `bert-base-uncased` tokenizer HEAD **ReadTimeout** during BLIP load (retried 5× then continued).

## Agent Read (inspected `compare_grid.png` / `identity_best` / `blip_rerank_best`)
- **Identity:** twin pyramidal masses — no clear volcano/crater distinction.
- **BLIP pick:** larger pyramidal mountain + smaller dark cone in front — better two-form separation than identity, still **soft geometric cones**, not an erupting volcano with crater.
- **Verdict:** SOFT-PASS candidate for “two shapes,” **not** a sealed noun-gate volcano pass. Prefer larger N offline-HF amplify next.

## Files
- `samples/compare_grid.png`
- `summary.json`
