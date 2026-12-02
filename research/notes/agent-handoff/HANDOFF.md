# Agent handoff — Sharif RIML Intro

**Written:** 2026-12-02 (local).  
**For:** any new Cursor / coding agent continuing this project.  
**Skill entrypoint:** `.cursor/skills/riml-continue/SKILL.md`

## One-paragraph status

We are amortizing ReNO-style initial-noise optimization for frozen SD-Turbo on T2I-CompBench-style prompts. The four-reward teacher clearly beats random initial noise on audited held-out Disentangled BLIP-VQA (**0.7427** vs **0.6135**). Learned mappers M1/M2 sit **below** random (**0.5890 / 0.5881**). Supervised latent-MSE paths collapse to identity; ImageReward-only TTO raises IR without reliable attribute binding. The open goal is still sealed Equal-cat BLIP-VQA &gt; **0.6135** with Read-validated samples. Phase A joint 50-point ReNO gate notebook is ready but **not pushed** because primary/secondary GPU remaining is **0.00h** until **2026-12-05**. launchd `com.riml.push-reno-gate` watches quota.

## Where things are

| | |
|--|--|
| Disk | `/Users/alinikkhah/Documents/02 Research/Labs/RIML Sharif/Intro` |
| Git | local `main`; `origin` = `https://github.com/AliNikkhah2001/Sharif_RIML.git` (empty remote until first push) |
| Results README | repo-root `README.md` |
| This handoff pack | `research/notes/agent-handoff/` |
| Machine state | `artifacts/agent_handoff_state.json` |

## Success criteria (fail closed)

1. New sealed Equal-cat Disentangled BLIP-VQA mean **&gt; 0.6135** (campaign bar often **≥ 0.6435**).
2. Matched Read-inspected samples showing binding gains (not IR-only crops).
3. No invented metrics; label dry-runs / smoke / partials honestly.
4. Do not claim Recovery% without a predeclared teacher-gain gate.

## What to do next (ordered)

1. Run `src/riml_goal_status.py` and read `artifacts/push_reno_gate_when_quota/status.json`.
2. Poll `artifacts/kaggle_accounts/kaggle_as.sh primary quota`.
3. If GPU remaining is **0**: do not push kernels. Optional offline work only (noun-min BoN, report sync, residual analysis). Append to durable log.
4. If GPU remaining **&gt; 0** and `pushed=false`:
   - Push `notebooks/kaggle_short_reno_gate` (50-pt joint ReNO). Follow `notebooks/kaggle_short_reno_gate/README.md`.
   - Download outputs; run score analyzers; **Read** bird / square tin / volcano best PNGs.
   - Only if noun gate passes: proceed to equal-cat 180 + BLIP follow-on.
   - After gate session idle: texture resume shards for 29 missing pairs.
5. Sync report claims only after measured numbers exist.

## Do not do

- Push while GPU remaining is 0.00h.
- Push IR-only priority kernel as Phase A.
- Promote MSE≈identity checkpoints.
- Treat IR↑, CLIP↑, or noun-min BoN as Equal-cat BLIP.
- Load a second local SD-Turbo while a long MPS TTO still holds unified memory (if any).
- Commit credentials, KGAT tokens, or Vast keys (historical chats may contain pastes — never re-emit them into files).

## Key measured numbers (pinned)

See root `README.md` and `artifacts/kaggle_vqa_v9_primary/vqa_summary.json`.

Partial export residuals: within-prompt Δ cosine ~0.01; identity val MSE 0.041105; M2 best +0.23%.  
IR-TTO v2 mean ΔIR ~+0.91; amortize holdout −10.1%.

## Chat / transcript map

Compact narrative: `CONVERSATION_COMPACT.md`.  
Full JSONL under agent-transcripts (IDs in skill `reference.md`). Cite chats as `[title](uuid)`.

## Preference reminders (from AGENTS.md)

Multi-agent critique loops; real Kaggle GPU when available; official BLIP-VQA only for alignment claims; five truthful LaTeX variants; continuous durable logging; pin ReNO semantics/hashes; user has authorized the research approach — do not stall on speculative permission guesses.
