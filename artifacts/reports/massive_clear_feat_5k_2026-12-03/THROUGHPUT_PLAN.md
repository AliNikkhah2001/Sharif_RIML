# Throughput plan — RTX 4050 6GB

## Pipeline (fixed)

1. **Generate** `N` one-step SD-Turbo FP16 latents on **CUDA** (`.venv`, `RewardStableDiffusion.apply`, revision `b261bac6fd2cf515557d5d0707481eafa0485ec2`).
2. **CLIP shortlist** on **CPU** (`clip.load("ViT-B/32")`, noun phrase list = two attribute slots). Matches `src/blip_rerank_bon_candidates.py`.
3. **Unload SD** (`del pipe`, `torch.cuda.empty_cache()` every 4 gens and before BLIP).
4. **BLIP slot-product** on shortlist + identity k0 (`.venv-blip`, CompBench `BLIPvqa_eval`, `transformers` 4.49 — **not** 5.x).
5. **Write** shard `summary.json` + PNGs; append one ledger row.

## Memory discipline

| Stage | Device | Peak VRAM (planning band) |
|-------|--------|---------------------------|
| SD-Turbo FP16 | CUDA | ~3.5–4.5 GB |
| CLIP ViT-B/32 | CPU | ~0 on GPU |
| BLIP-VQA large | CPU (default) | ~0 on GPU |
| BLIP-VQA large | CUDA (optional) | +1.2–1.8 GB — only after SD deleted |

**Rule:** Never hold SD pipe and BLIP on CUDA simultaneously on 6 GB.

## Batching knobs

| Parameter | Default | OOM fallback |
|-----------|---------|--------------|
| `N` candidates | 32 | 24 |
| Shortlist | 8 | 6 |
| Concurrent jobs | 1 | 1 |
| SD micro-batch | 1 latent | 1 |

Hard gate prompts (`color_val:136`, `shape_val:83`, `shape_val:181`, `shape_val:96`, `texture_val:30`) keep **N=32**; drop to N=24 only after a logged OOM on that prompt.

## Measured anchor (this host)

- `color_val:136`, N=32: **28.7 s** wall (`artifacts/reports/blip_rerank_bird_bear_laptop_smoke/summary.json`).
- Planning band fresh run: **35–55 s** p50, **60–90 s** p90 per `(prompt_id, seed)`.

## Resume semantics

Mirror existing per-`k` PNG reuse in `blip_rerank_bon_candidates.py`:

- Shard dir: `artifacts/datasets/massive_clear_feat_5k_2026-12-03/shards/{prompt_id_sanitized}/seed_{latent_seed}/`
- If all `k00..k{N-1}.png` exist, skip SD and only rerun CLIP+BLIP (still unload SD if pipe would load).
- Treat shard **done** when `summary.json` exists and ledger `record_id` already appended (dedupe).

## Subprocess split (recommended refactor)

Current script loads BLIP in-process after SD delete. For stricter env isolation:

1. Phase A (`.venv`): write `candidates.json` + PNGs only (SD+CLIP).
2. Phase B (`.venv-blip`): read shortlist paths, write BLIP fields into `summary.json`.

Same files on disk; avoids `transformers` 5.x pollution in `.venv`.

## Hitting 5,000 successes

| Assumption | Attempts needed | Wall @ 60 s/attempt |
|------------|-----------------|---------------------|
| Yield 0.93 (gate-15 prior) | 5,376 | ~90 h |
| Yield 0.55 (expanded bank, conservative) | 9,091 | ~152 h |
| Yield 0.85 (train-heavy, optimistic) | 5,882 | ~98 h |

**Strategy:** Label primarily from **train-split** CompBench prompts (see split policy). Reserve **validation/test** prompts for periodic generalization checks only — do not count test-split rows toward the 5k production quota unless user explicitly overrides.

## Ops

- One prompt per process (documented in `LAPTOP_GPU_CONTINUE.md`).
- Log `progress.jsonl`: `ts`, `prompt_id`, `seed`, `wall_sec`, `cuda_max_memory_allocated_mb` if available.
- Sync ledger to durable-results log when counters cross 500 / 1000 / 5000.