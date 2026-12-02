# Massive clear-feat labeling — RTX 4050 6GB experiment plan

**Date:** 2026-12-03  
**Hardware target:** NVIDIA GeForce RTX 4050 Laptop GPU, 6 GB VRAM (`artifacts/reports/laptop_cuda_continue_2026-12-02/REPORT.md`)  
**Working method (only):** SD-Turbo one-step FP16 (`.venv`) → CLIP shortlist on CPU (`.venv`) → Disentangled BLIP slot-product (`.venv-blip`, `transformers==4.49`)  
**Not Equal-cat:** Local slot-product BoN is **not** sealed Equal-cat Disentangled BLIP-VQA **0.6135**. Do not invent Equal-cat scores.

## Goal

Produce **≥ 5,000** rows with `success: true` in `binding_improvement_label_schema_v1` (see `schemas/binding_improvement_label_schema.json`), each recording a measured binding improvement vs identity for one `(prompt_id, latent_seed, method)` triple.

## Evidence anchors (measured on this project — do not extrapolate as Equal-cat)

| Anchor | Value | Source |
|--------|------:|--------|
| Gate-15 frac Δ BLIP product > 0 | 0.93 | `artifacts/reports/blip_rerank_merged_2026-12-02/summary.json` |
| Gate-15 mean Δ BLIP product | +0.362 | same |
| Bird/bear CUDA smoke wall (N=32) | 28.7 s | `artifacts/reports/blip_rerank_bird_bear_laptop_smoke/summary.json` |
| Random Equal-cat (sealed bar) | 0.6135 | `research/PROJECT_BRIEF.md` / vqav9 |

## Artifact index (implementation agent creates / maintains)

| Path | Purpose |
|------|---------|
| `schemas/binding_improvement_label_schema.json` | JSON Schema + example row for ledger |
| `configs/throughput_rtx4050_6gb.json` | Batching, envs, resume, concurrency |
| `THROUGHPUT_PLAN.md` | Human-readable 6GB runbook |
| `configs/prompt_bank_spec.json` | CompBench source pins + expansion rules |
| `configs/attribute_slots_overlay.json` | Slot specs beyond gate-15 `ATTRIBUTE_SLOTS` |
| `PROMPT_BANK_EXPANSION.md` | How to build `prompt_bank.jsonl` |
| `TRAIN_EVAL_PROMPT_DISJOINT_PROTOCOL.md` | Splits + leakage guards |
| `configs/split_policy_massive_clear_feat.json` | Prompt-disjoint train/val/test for this campaign |
| `METHOD_KILL_CRITERIA.md` | Stop rules (IR-only, MSE, etc.) |
| `EXPERIMENT_MATRIX.json` | Methods × splits × sample quotas |
| `RESOURCE_ESTIMATE.json` | VRAM / wall / storage ranges |
| `REPRODUCIBILITY_CHECKLIST.md` | Pre-flight + per-shard logging |
| `GO_NO_GO_SCALING.md` | Gates before overnight / Kaggle scale |

## Code entrypoints (embed in orchestrator; do not fork protocol)

- `src/blip_rerank_bon_candidates.py` — primary `blip_rerank` method
- `src/blip_attr_decompose_probe.py` — optional decomposed BLIP ablation
- `src/noun_min_bon_select.py` — **negative control only** (weaker than BLIP-rr on gate-15)
- `src/volcano_augprompt_bon.py` — prompt-variant ablation for `shape_val:181` only unless extended per spec

## Ledger layout (implementation)

```
artifacts/datasets/massive_clear_feat_5k_2026-12-03/
  ledger.jsonl          # append-only; one schema row per attempt
  shards/               # per (prompt_id, seed) run dirs mirroring blip_rerank --out
  counters.json         # successes, attempts, by split/method
  progress.jsonl        # ts, prompt_id, seed, wall_sec, vram_peak_mb
```

## Implementation order

1. Profile OOM on 4050 (`configs/throughput_rtx4050_6gb.json` smoke flags).
2. Build `prompt_bank.jsonl` per `PROMPT_BANK_EXPANSION.md` + freeze split column from `configs/split_policy_massive_clear_feat.json`.
3. Run shard loop with resume; append `ledger.jsonl`.
4. Periodic Read audit (cricket policy); flip `success` / `fail_closed_reason` where Read contradicts metric.
5. Stop when `counters.json.successes >= 5000` or kill criteria fire.