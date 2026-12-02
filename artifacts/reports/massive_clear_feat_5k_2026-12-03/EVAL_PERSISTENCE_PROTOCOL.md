# Val persistence evaluation protocol (massive clear-feat 5k)

**Scope:** Decide whether **major BLIP-rr binding improvements** observed on train prompts **persist** on held-out **val** prompts from `examples/dataset/{color,shape,texture}_val.txt`.  
**Out of scope:** Equal-cat BLIP-VQA, CompBench promotion, or beating random **0.6135**.

## Metric honesty (non-negotiable)

| Field | Value |
|-------|--------|
| Scorer | BLIP slot-product rerank (`delta_blip_vs_identity`) |
| `not_equal_cat_blip` | **true** on every ledger row and every eval report |
| `equal_cat_blip_claimed` | **false** — never set in persistence outputs |

No persistence document may cite Equal-cat unless a **separate** official Equal-cat pipeline run is archived.

## Inputs (authoritative)

| Path | Role |
|------|------|
| `ledger.jsonl` | One JSON object per attempt; schema `massive-clear-feat-ledger-v1` |
| `successes/train/...` | Confirmed train successes (PNG + optional sidecar JSON) |
| `successes/val/...` | Confirmed val successes (required for val generalization) |

**Attempt:** one ledger row (may repeat `prompt_id` across streams / N / ideas).  
**Success:** `success: true` per campaign rules (`delta_min`, `slot_min`, files on disk).  
**Major:** `major_improvement: true` iff success and `delta_blip_vs_identity ≥ 0.20`.

Splits come from ledger `split` (`train` | `val`). Do not relabel from filename alone.

## Executor

```bash
# from repo root, .venv active
python src/massive_clear_feat_eval_persist.py

# fail-closed promotion check (CI / human gate)
python src/massive_clear_feat_eval_persist.py --claim-persistence
```

**Outputs:**

- `eval/persistence_report.json` — machine-readable, schema `massive-clear-feat-persistence-eval-v1`
- `eval/persistence_report.md` — human summary

## Computed statistics

Per split (`train`, `val`):

1. `attempts`, `successes`, `majors`
2. `success_rate`, `major_rate`, `major_among_successes_rate`
3. `delta_blip_vs_identity` mean/median over all attempts with Δ recorded
4. **By category** (`color`, `shape`, `texture`): same counts
5. **Bootstrap 95% CI** (2000 draws, seed 20261203±split) for success_rate and major_rate **only if** `attempts ≥ 30` for that split

Cross-check: every `success: true` row must have `success_image_path` file present under the report tree.

## Persistence gates (fail closed)

### Gate 0 — Disclosure

All rows and the report must carry `not_equal_cat_blip: true`. Otherwise **exit 1**.

### Gate 1 — Minimum val coverage (hard stop for claims)

**`val_attempts ≥ 30`.**  
If lower: `verdict = insufficient_val_data`, `persistence_claim_permitted = false`, `fail_closed = true`.  
**`--claim-persistence` exits 1** with an explicit error. Do not verbally claim “majors persist on val” in reports or README.

### Gates 2–6 — Evidence (only evaluated when Gate 1 passes)

| ID | Criterion | Purpose |
|----|-----------|---------|
| G3 | `val majors ≥ 3` | Avoid single-prompt flukes |
| G4 | `val success_rate ≥ 0.15` | Aligns with Idea A train expansion floor |
| G5 | `val_major_rate ≥ 0.25 × train_major_rate` (if `train_attempts ≥ 30`) | Train–val rate not collapsed |
| G6 | Bootstrap `major_rate` 95% CI lower bound `> 0` (if bootstrap run) | Majors not explainable as noise at current n |

**`persistence_supported = true`** only if G1, G3, G4 pass **and** (G5 **or** G6) pass.

| Verdict | Meaning |
|---------|---------|
| `insufficient_val_data` | `val_attempts < 30` |
| `not_demonstrated` | Enough val attempts, gates failed |
| `supported` | Gates satisfied — majors plausibly persist on val (still **not** Equal-cat) |

## What this protocol does **not** prove

- That BLIP-rr Δ correlates with Equal-cat BLIP-VQA
- That the 5k quota is met (`target_successes` tracked separately in `status.json`)
- Visual binding without **Read** audit on val successes (recommended: 100% Read on val successes before external claims; see `TRAIN_EVAL_PROMPT_DISJOINT_PROTOCOL.md` R5)

## Reporting rules

1. Always quote **train and val** rates side by side with attempt counts.
2. If bootstrap CIs exist, quote point estimate + CI; label CI as **descriptive**, not a hypothesis test.
3. Never substitute train-only major counts as evidence of val persistence.
4. Link artifacts: `eval/persistence_report.json` revision + ledger line range / git commit.

## Current campaign expectation (2026-12-03)

Early ledger may be train-only with `val_attempts = 0`. That state is **honest** and must remain `insufficient_val_data` until ≥30 val attempts are logged.