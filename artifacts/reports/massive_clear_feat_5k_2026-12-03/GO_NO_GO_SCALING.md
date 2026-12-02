# Go / no-go scaling gates

## Go — start overnight shard loop

All required:

1. Bird/bear smoke reproduced on this host (Δ and wall within 2× of `28.7 s` anchor OR explain resume-only path).
2. OOM probe: one **N=32** and one **N=24** shard complete without `infrastructure_oom`.
3. `.venv-blip` BLIP yes-prob on a known PNG matches prior run within `1e-4` per slot (regression).
4. `prompt_bank.jsonl` built with checksum sidecar; train rows ≥ 500.
5. `ledger.jsonl` writer tested (10 shards, idempotent re-run).

## Go — continue past 1,000 successes

1. Train rolling yield (last 500 attempts) ≥ **0.40** OR documented slot-parser fix deployed.
2. Disk projection < **60 GB** at current retention policy.
3. No campaign-level kill from `METHOD_KILL_CRITERIA.md`.

## Go — declare 5,000 quota met

1. `counters.successes_labeling_eligible >= 5000` from ledger recount (not counter file alone).
2. Validation wave `eval_*` exists with ≥ 1 snapshot after 2,500 successes.
3. Read audit: 0 uncorrected `read_reject_cricket` among counted successes (retroactive fixes allowed).
4. Report states **local slot-product only** — Equal-cat still pending official evaluator.

## No-go — stop and escalate

| Trigger | Action |
|---------|--------|
| 2× consecutive OOM at N=24 | Pause; CPU SD not authorized without user approval (too slow) |
| BLIP transformers drift to 5.x | Fix env before next shard |
| Validation mean Δ < 0 on two consecutive waves | Halt Tier D expansion; review slots |
| Attempt to use IR-only / MSE mapper for labels | Kill run — wrong protocol |

## Kaggle scale (out of scope for 4050 plan)

Remote GPU longrun (`notebooks/kaggle_clear_feat_longrun`) requires separate **≥10h** self-contained approval per `kaggle-cpu-short-vs-gpu-long-policy`. This 5k plan is **laptop-first**; Kaggle is follow-on for Equal-cat, not for duplicating ledger without export manifest.