---
name: riml-continue
description: >-
  Continue the Sharif RIML SD-Turbo / ReNO noise-mapper research from the current
  measured state. Use when resuming this workspace, Dec-5 Kaggle gate work,
  Equal-cat BLIP-VQA, teacher/mapper experiments, or any claim about beating
  random 0.6135.
---

# Continue Sharif RIML noise-mapper research

## Read these first (in order)

1. Root `README.md` § **Latest improvement research** — BLIP-rerank 15/15 gate (mean Δ +0.362); continue from here
2. `artifacts/reports/blip_rerank_merged_2026-12-02/REPORT.md` — full per-prompt table
3. `research/notes/agent-handoff/HANDOFF.md` — current state, next actions, fail-closed rules
4. `research/notes/agent-handoff/CONVERSATION_COMPACT.md` — compacted chat timeline
5. `artifacts/agent_handoff_state.json` — machine-readable snapshot
6. `AGENTS.md` — durable preferences
7. `notebooks/kaggle_short_reno_gate/README.md` — Dec-5 Phase A runbook
8. `artifacts/gate_dec5_acceptance_checklist.md` — noun gate acceptance

Do **not** re-litigate settled falsifications below. Do **not** invent Equal-cat scores. BLIP-rerank BoN ≠ sealed Equal-cat **0.6135**.

## Goal (still open)

Beat sealed Equal-cat Disentangled BLIP-VQA random baseline **0.6135** (prefer ≥ **0.6435** = random+0.03). Teacher reference **0.7427**. Produce Read-inspected image samples that show real binding gains.

| Method | Equal-cat BLIP-VQA |
|--------|-------------------:|
| Random | **0.6135** |
| Teacher | **0.7427** |
| M1 | 0.5890 |
| M2 | 0.5881 |

Source: `artifacts/kaggle_vqa_v9_primary/vqa_summary.json`. Compatibility-adapted evaluator; M3 soft-failed / omitted.

## Settled falsifications (do not promote these)

- Offline MSE / FiLM / HyperNoise / bottleneck-MLP / M2 CVAE on teacher `z*` → ≈ identity (~0.041). Gains &lt;0.5%. Train can memorize; val does not transfer.
- Within-prompt seed residuals are nearly orthogonal (~0.01 cosine). Text-mean Δ is useless.
- ImageReward-only TTO raises IR and often **fails binding** (missing bird/tin/volcano; lanterns vs stoplights).
- Amortizing IR-TTO targets: holdout val MSE **worse** than identity (−10.1% on v2 6/2 split).
- M2 multi-sample K=8 oracle by latent MSE: still +0.23% vs identity — not a path.

## Mainline next (Phases A→D)

1. **Phase A (blocked on GPU until 2026-12-05):** push `notebooks/kaggle_short_reno_gate` → `alinikkhah2001/reno-short-multireward-gate-v1`. Joint four-reward ReNO, **50 points / 49 updates**, 15 gate prompts, T4. Saved frame = joint weighted-loss argmin (**not** IR-only).
2. **Noun Read gate:** bird (`color_val:136`), square tin (`shape_val:83`), volcano (`shape_val:181`). Use `artifacts/gate_dec5_acceptance_checklist.md`. Loss drop alone is not a pass.
3. **Texture resume (after gate session idle, GPU&gt;0):** push `artifacts/kaggle_teacher_expscale_resume_r1/shard{0,1}` for 29 missing texture val pairs.
4. **Phase B:** only after noun pass → `notebooks/kaggle_equal_cat_180` then CUDA `src/equal_cat_blip_vqa_followon.py`.
5. **Do not push** `reno-short-tto-priority-v1` as the Phase A screen.

## Ops facts

| Item | Value |
|------|-------|
| Local root | `/Users/alinikkhah/Documents/02 Research/Labs/RIML Sharif/Intro` |
| Git remote | `https://github.com/AliNikkhah2001/Sharif_RIML.git` (public; empty as of 2026-12-02 until push) |
| Primary Kaggle | `alinikkhah2001` via `artifacts/kaggle_accounts/kaggle_as.sh primary` |
| Secondary | `alinikkhahiyan` via `kaggle_as.sh secondary` |
| GPU as of last poll | **0.00h** remaining both accounts; refresh **2026-12-05T00:00:00** |
| Autopush | launchd `com.riml.push-reno-gate` → `src/push_reno_gate_when_quota.py` |
| Status JSON | `artifacts/push_reno_gate_when_quota/status.json` |

Credentials for resume are AES-encrypted at `secrets/agent_credentials.enc`. Decrypt with the password in `secrets/README.md` / `bash secrets/restore_credentials.sh` (owner-authorized). Do not commit plaintext tokens. Re-auth with refresh flow if CLI says Authentication required.

## Immediate commands for a new agent

```bash
cd "/Users/alinikkhah/Documents/02 Research/Labs/RIML Sharif/Intro"
.venv-tto/bin/python src/riml_goal_status.py
cat artifacts/push_reno_gate_when_quota/status.json
artifacts/kaggle_accounts/kaggle_as.sh primary quota
```

If GPU remaining &gt; 0 and `pushed=false`, follow `notebooks/kaggle_short_reno_gate/README.md` push order. If remaining is 0, do **not** push; do offline diagnostics only and keep logging honestly.

## Evidence rules

- Synthetic / CPU smoke / dry-run ≠ research evidence.
- IR / CLIP / noun-min BoN ≠ Equal-cat BLIP-VQA.
- Fail closed: no fabricated metrics, plots, or “passed” gates.
- Primary alignment metric remains official Disentangled BLIP-VQA Color/Shape/Texture.
- Prefer multi-agent critique (Researcher / ML / Implementation / Report / Evaluator).
- Prefer real Kaggle GPU once quota exists; do not stall in endless local synthetic loops.
- Append measured continuations to `research/notes/durable-results-log-2026-12-01.md` and `artifacts/IMPROVEMENT_LOG.md`.

## Optional parallel (not promotion)

- Noun-min CLIP Best-of-N: `src/noun_min_bon_select.py` (clear bird/bear feat on 2026-12-02; still not Equal-cat).
- M2 partial GPU train after dataset mount: `notebooks/kaggle_teacher_joint_m2_partial_dec5` + dataset `alinikkhah2001/mapper-expscale-partial-v1` — expect identity plateau unless reward/BLIP selection changes.
- Report sync: `reports/` five variants; keep claims truthful.

## Deeper reference

See `reference.md` in this skill folder for artifact paths, rejected paths, transcript IDs, and Dec-5 kernel inventory.
