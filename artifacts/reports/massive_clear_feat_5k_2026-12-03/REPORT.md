# Massive clear-feat campaign report

Updated: 2026-12-02T22:29:44.955978+00:00
Idea: `A` (mainline KEEP per PARALLEL_IDEA_RANKING.md)

## Live counts
- successes: **4** / 5000 (train=4, val=0)
- majors (Δ≥0.20): 3 (train=3, val=0)
- attempts: 4 (errors=0)
- last: `A|color_train:0|stream1|N8` success=True Δ=0.056413429999999876 wall=19.28116488456726s

## Method
SD-Turbo FP16 × N=8 → CLIP noun shortlist=4 → BLIP slot-product (`.venv-blip`, CPU) → labeled success if non-identity pick, Δ≥0.05, all slots ≥0.55.

## Honesty
BLIP-rr diagnostic only (`not_equal_cat_blip: true`). Sealed Equal-cat gate remains open until official CompBench Disentangled BLIP-VQA > 0.6135.

## Artifacts
- `ledger.jsonl`, `status.json`, `PARALLEL_IDEA_RANKING.md`, `EVAL_PERSISTENCE_PROTOCOL.md`
- `samples/` small gallery (bulk `generated/` + `successes/` gitignored)
- Runner: `src/massive_clear_feat_campaign.py` + `scripts/run_massive_clear_feat_watchdog.sh`
