# Massive clear-feat 5k campaign — 2026-12-03

**Goal:** ≥ **5000** successful labeled binding-improvement samples on local RTX 4050 CUDA, with distinct major-improvement cases that **persist on held-out val prompts**. Open project gate remains sealed Equal-cat BLIP-VQA **> 0.6135** (this campaign is a diagnostic/scale path, **not** Equal-cat).

## Method (only)

SD-Turbo one-step FP16 × N seeds → CLIP noun shortlist → BLIP slot-product rerank → label.

**Do not revive:** MSE/HyperNoise/bottleneck mappers; ImageReward-only TTO as promotion path.

## Success label (fail closed)

A run on prompt \(p\) is **success** iff:

1. `best_blip_product - identity_blip_product >= delta_min` (default **0.05**)
2. Every slot yes-prob of the best pick `>= slot_min` (default **0.55**)
3. Image files exist on disk under `successes/`

Each successful pick counts **1** toward the 5000. Records carry `not_equal_cat_blip: true`.

**Major improvement case:** success with `delta >= 0.20` (report separately).

## Splits

| Split | Source | Role |
|-------|--------|------|
| train | `examples/dataset/{color,shape,texture}_train.txt` | Volume / discovery |
| val | `examples/dataset/{color,shape,texture}_val.txt` | Persistence check — **no hyperparam fishing** |

Prompt IDs: `{cat}_train:{i}` / `{cat}_val:{i}` (**1-based** line index in the source `.txt`, same as `t2i_prompt_manifest`).

## Parallel ideas (expand winners only)

| Idea | Status | Expand if |
|------|--------|-----------|
| A Standard BLIP-rr N=12 | mainline | success rate ≥15% on train |
| B Aug-prompt generate / score original slots | parallel | helps volcano-like failures; kill if cricket-style metric lies |
| C Attr-decompose secondary questions | parallel | after A plateaus on hard nouns |
| D Higher N=32 amplify on val majors only | after A | majors persist on val |
| MSE / IR-only | **killed** | — |

## Throughput sketch (6 GB)

Unload SD before BLIP (subprocess `.venv-blip`). Expect ~1–3 min/prompt at N=12. 5000 successes at 20% rate ⇒ ~25k prompt runs worst case; resume + overnight loops required.

## Outputs

`artifacts/reports/massive_clear_feat_5k_2026-12-03/` — `ledger.jsonl`, `status.json`, `successes/`, `eval/`, `REPORT.md`.

## Honesty

BLIP-rr Δ ≠ Equal-cat. Push measured artifacts only. Continue until breakthrough evidence: many majors + val persistence + path toward Equal-cat.
