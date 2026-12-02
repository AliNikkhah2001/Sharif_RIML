# Train / eval prompt-disjoint protocol

## Objective

Ensure binding-improvement labels used for training or method selection are checked on **held-out prompts**, not held-out seeds alone. Matches assignment spirit: 90/15/15 prompt-disjoint split (`research/PROJECT_BRIEF.md`).

## Authoritative split artifacts

| Artifact | Role |
|----------|------|
| `artifacts/t2i_compbench_prompt_manifest_candidate_v2_2026.json` | 120-prompt assignment candidate (`train` 90 / `validation` 15 / `test` 15) |
| `configs/split_policy_massive_clear_feat.json` | Campaign-specific rules for what counts toward 5k vs eval |
| `notebooks/kaggle_short_reno_gate/short_reno_gate_entry.py` | Gate 15 ids — `split: gate15_holdout` |

**Warning:** Manifest status is `DRAFT_REQUIRES_INDEPENDENT_SEMANTIC_REVIEW`. Do not seal test prompts for tuning. For this clear-feat campaign, **test split rows are eval-only and excluded from the 5k counter**.

## Rules

### R1 — Prompt-disjoint improvement checks

- **Training / quota labels:** `split ∈ {train, gate15_holdout}` and `labeling_eligible: true`.
- **Selection / early stopping:** May use **validation** prompts only with preset dashboards — no hyperparameter sweep on validation BLIP deltas for this campaign (inference-only BoN has no trainable weights; validation is for **generalization reporting**).
- **Test split:** Run only in frozen checkpoints of the orchestrator config; never adjust N, shortlist, or slot heuristics based on test deltas.

### R2 — No seed leakage framing

Multiple seeds per prompt are **not** a substitute for prompt holdout. Report:

- `mean_delta_by_prompt` (train)
- `mean_delta_by_prompt` (validation) — compare to train distribution
- Fraction Δ>0 on validation (expect drop vs gate-15 prior **0.93**)

### R3 — Gate 15 holdout

Gate prompts are disjoint from assignment 120 by design (mapper val pick). Tag `split: gate15_holdout`. Include in train quota but **exclude** from assignment test/val overlap checks.

### R4 — Periodic eval cadence

Every **500** new `success: true` train rows:

1. Run fixed seed list on all **15 validation** manifest prompts (not CompBench full val 300).
2. Write `artifacts/datasets/massive_clear_feat_5k_2026-12-03/eval_snapshots/eval_{n}.json` with per-prompt Δ; no invented aggregates beyond measured means.

### R5 — Read audit stratified by split

- **Train:** sample 1% successes for Read (`read.status`).
- **Validation / test:** Read **100%** of claimed successes before citing generalization (small N).

Cricket policy (`shape_val:96`): high Δ without visible cricket → `success: false`, `fail_closed_reason: read_reject_cricket` retroactively.

## Mapper / teacher experiments (out of scope for 5k)

If rows later feed M1–M3:

- Never train on `validation` or `test` prompts.
- Keep teacher targets (`z*`) disjoint per prompt_id the same way.

## Implementation checklist

- [ ] `prompt_bank.jsonl` carries `split` and `labeling_eligible`
- [ ] Ledger rows copy `split` from bank
- [ ] `counters.json` tracks `successes_train`, `successes_gate15`, `successes_val` separately
- [ ] Orchestrator refuses to increment `successes_toward_5000` when `split` is `validation` or `test`