# Lane-B early COMPLETE — nested work dir / import cache (2026-12-03)

## What happened

Kernel `cyrusgreatpowerful/riml-clear-feat-longrun-10h-v2` reached **COMPLETE** in ~20 min
with `baseline_finished`, tin/`shape_val:83` OK, then **3/3 extra rounds failed** and
tripped `MAX_CONSECUTIVE_FAILS` with **~9.66 h remaining**.

Not the prior SyntaxError / seed-index / disk-storm failures.

## Root cause

1. Baseline: `RIML_GATE_OUT=/kaggle/working/clear_feat_longrun` → `work=out.parent=/kaggle/working`
   → ReNO at `/kaggle/working/reno`; classes cached in `sys.modules`.
2. Extra round: `RIML_GATE_OUT=.../round_0N` → `work=.../clear_feat_longrun` → new clone at
   `.../clear_feat_longrun/reno`.
3. `_load_checkout_class` still resolved `models.RewardStableDiffusion` from the **baseline**
   path → `RuntimeError: unexpected source for RewardStableDiffusion: /kaggle/working/reno/...`.
4. Failure budget correctly stopped the retry storm (resilience worked); the **bug** was the
   nested work dir + stale import cache + full reinstall per round.

Secondary: notebook monkeypatched `gate.seed_for` for round offsets, then `cfe.main()`
overwrote it — rounds would have reused baseline seeds even if load had succeeded.

## Fix (v2.1 push)

- `RIML_WORK_DIR=/kaggle/working` pinned; `_work_dir()` never nests under `round_XX/`.
- `_load_checkout_class` drops stale `sys.modules` entries when checkout path mismatches.
- Process-level `_RUN_CUDA_MODEL_CACHE` → extra rounds print `reuse_loaded_models` (no re-pip/re-clone).
- `RIML_SEED_OFFSET` honored inside `clear_feat_wins_entry.main()`.
- Round `SystemExit(0)` treated as success; failures print traceback tails to kernel log.
- Early smoke BAD markers include `unexpected source`, `load_failed`, `failure budget exhausted`.

## Honest status

Baseline clear-feat samples from the aborted run are real and downloaded under
`artifacts/kaggle_cyrus_longrun_v2_download/`. They are **not** Equal-cat. Re-push required
for a full ≥10 h extra-seed longrun.
