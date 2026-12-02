# Agent findings merge — applied to live 5k campaign

Merged from parallel agents on 2026-12-03 without stopping Idea-A production.

## Sources

| Agent | Role | Applied? |
|-------|------|----------|
| [Researcher scale plan](1a63d30b-0190-4afd-9ae0-bb425b67435e) | 5 ranked 6GB experiments + Tier A/B labeling | Partially — see below |
| [ML Engineer plan](bc09afd8-896c-4c86-ac89-27a75c57632a) | Schema/throughput/split/kill docs under this folder | Yes (already landed) |
| [Implementation](1ae6085d-19f1-4119-9048-1b33e8a66f82) | Initial runner smoke | Superseded — live runner uses 0-based CompBench IDs, streams, idea tags, offline BLIP |
| [Evaluator](ce8d695b-ea39-42ff-a153-67632989db8e) | Val persistence script + protocol | Yes — `src/massive_clear_feat_eval_persist.py` |
| [Idea ranking](34be0f7c-ef1f-4f3b-849a-81957aa9268b) | A→B→D→C keep/kill | Yes — `PARALLEL_IDEA_RANKING.md`; Idea A running |

## Labeling honesty (critical)

Researcher distinguishes:

- **Tier A (auto):** BLIP-rr Δ + slot floors — what the live ledger currently counts as `success`
- **Tier B (Read):** Tier A + inspected PASS/SOFT-PASS — required before claiming “clear-feat validated” like `clear_feat_validated_read_2026-12-02`

Live campaign target **5000** is **Tier A metric successes** with `not_equal_cat_blip: true`. A separate Read queue will audit majors + all val successes; those become Tier B. **Do not equate Tier A count with Read-validated clear feats or Equal-cat.**

## Adopted into live ops

1. Keep **Idea A** mainline (N=8/shortlist=4 for laptop throughput; escalate N=32 only on val majors / hard probes per ranking).
2. **Kill** MSE/M1/M2/IR-only; cricket/container aug; volcano decomp-only.
3. **Val persistence** fail-closed until `val_attempts ≥ 30` (`EVAL_PERSISTENCE_PROTOCOL.md`).
4. Campaign script **chmod a-w** while running so parallel implementers cannot clobber the live runner.
5. Watchdog + progress push + 15m monitor loop remain armed.

## Deferred (do next when Tier A ≥200 or yield drops)

1. Adaptive N=16→32 on hard failures (Researcher #2).
2. Selective Idea **B** aug-prompt only on volcano-like shape ids.
3. Attr-decompose (#3) on Read-ambiguous majors.
4. Batched Read audit of majors → Tier B counter in `status.json`.
5. Re-queue attempt_keys that failed during the brief BLIP-server KeyError window.

## Not adopted

- Implementation agent’s **1-based** `prompt_id` scheme (conflicts with gate `color_val:136` semantics and our CompBench 0-based IDs).
- Claiming Equal-cat from slot-product Δ.
- Persisting flaky BLIP stdin/stdout server (disabled; one-shot `.venv-blip` remains).
