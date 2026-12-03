# Parallel agents status — 2026-12-03

Main Idea A campaign keeps the laptop CUDA. These lanes run **beside** it.

| Lane | Role | Status |
|------|------|--------|
| Campaign + watchdog | train-quota → 5000 | live (streams 0–1 active; capacity 6) |
| Live observe | classify / curves | web `:8765`, TB `:6006` |
| Cluster analyzer | prompt-family performance | refreshed on ledger (~3k rows); persistence **supported** |
| Tier B Read | best/worst visual binding | continuous; fail-closed on metric lies |
| Researcher | why best/worst + hypotheses | **done** → `RESEARCHER_CLUSTER_WHY_2026-12-03.md`, `RESEARCHER_HYPOTHESES_2026-12-03.md` |
| ML Engineer | action plan from clusters | **done** → `ML_CLUSTER_ACTION_PLAN_2026-12-03.md`, idle knobs, Read queue, CLI flags (live PID keeps old in-memory code) |
| H3 diagnostic | min-slot vs product on FAIL-CLOSED | **done (partial)** → `H3_OFFLINE_MINSLOT_DIAGNOSTIC_2026-12-03.md` — min≈prod; full re-rank needs kept shortlist scores |
| Evaluator | ACTIVE GOAL scorecard | **done** → `EVALUATOR_GOAL_AUDIT_2026-12-03.md` — overall **FAIL / not complete**; CUDA left running |
| Equal-cat | sealed CompBench BLIP-VQA | staged only until GPU quota (~2026-12-05) |

**Dataset pin:** stock CompBench prompts only; streams ≠ dataset extension.
