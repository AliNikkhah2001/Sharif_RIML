# Prompt bank expansion

## Sources (pinned)

Use the six CompBench list files at revision `4aa404212eb5d06e5adbcd9cee696c750d0d25a5` (hashes in `configs/prompt_bank_spec.json`). Build from local checkout `data/external/T2I-CompBench` after clone.

Do **not** use `artifacts/synthetic_prompt_pool_merged_v1.json` for the 5k quota without explicit protocol change (status: synthetic candidate, not teacher data).

## Tiers

### Tier A — Gate 15 (regression)

Copy `GATE_PROMPTS` + `ATTRIBUTE_SLOTS` from `notebooks/kaggle_short_reno_gate/short_reno_gate_entry.py` (digest `1baef4609b6c…`). Mark `split: gate15_holdout`. Run with **N=32** always.

### Tier B — Assignment 120 (split-respecting)

Import rows from `artifacts/t2i_compbench_prompt_manifest_candidate_v2_2026.json`:

- **Labeling toward 5k:** `split == train` only (90 prompts).
- **Eval probes:** `validation` / `test` (15+15) — no counting toward 5k unless user overrides.
- Slots: use gate overlay when `prompt_id` matches gate; else `configs/attribute_slots_overlay.json`.

### Tier C — CompBench `*_val.txt` (300×3)

Include in `prompt_bank.jsonl` with `split: validation`, `labeling_eligible: false`. Use for **held-out prompt** checks after every 500 train successes.

Filter: contains ` and `, exclude crowd/multi-object sentences (see `prompt_bank_spec.json`).

### Tier D — CompBench `*_train.txt` (700×3)

Deterministic subsample up to **350 prompts per category** (seed `20261203`) after excluding any prompt text/id appearing in Tier B val/test manifests.

Auto-build slots; reject rows that hit `slot_spec_low_confidence`.

## Seeds per prompt

Align with assignment policy where possible:

- For Tier B rows, reuse the 12 `noise_seeds` strings from the manifest (parse as u64 for `--seed` per project seed policy in `src/t2i_prompt_manifest.py`).
- For Tier D expansion, use 12 streams:  
  `seed_s = first_u64(SHA256("massive-clear-feat-v1|20261203|{prompt_id}|stream{s}"))` for `s in 0..11`.

Each `(prompt_id, latent_seed)` is **one ledger attempt** (one identity vs best pair).

## Slot spec workflow

1. If `prompt_id in ATTRIBUTE_SLOTS` → copy verbatim.
2. Else if `manual_overrides[prompt_id]` in overlay → use.
3. Else run `auto_slot_rules` → set `slot_confidence` in `attribute_slots.json`.
4. If confidence low → still run optional probe with `fail_closed_reason: slot_spec_low_confidence` and `success: false` (do not count toward 5k).

## Volcano / aug-prompt exception

For `shape_val:181` only, allow parallel shard with `volcano_augprompt` method and augmented `text_gen` from overlay. Ledger `method` field distinguishes from standard `blip_rerank`.

## Deliverable files (implementation)

| File | Content |
|------|---------|
| `artifacts/datasets/massive_clear_feat_5k_2026-12-03/prompt_bank.jsonl` | One JSON object per line: `prompt_id`, `category`, `text`, `split`, `labeling_eligible`, `slots`, `seeds[]` |
| `artifacts/datasets/massive_clear_feat_5k_2026-12-03/attribute_slots.json` | Merged map `prompt_id → {slots, confidence, required_nouns?}` |
| `src/build_massive_clear_feat_prompt_bank.py` | Deterministic builder; writes SHA-256 manifest sidecar |

## Volume check (planning)

- Tier B train: 90 prompts × 12 seeds = **1,080** attempts
- Tier D cap: 350×3 × 12 = **12,600** attempts (upper bound)
- Gate 15 × 12 = **180** attempts

At gate-like yield, train tiers alone exceed 5k attempts; **stop early** when `counters.json.successes >= 5000` to save disk (see `RESOURCE_ESTIMATE.json`).