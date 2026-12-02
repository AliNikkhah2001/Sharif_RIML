# Agent handoff — Sharif RIML Intro

**Written:** 2026-12-02 (local).  
**For:** any new Cursor / coding agent continuing this project.  
**Skill entrypoint:** `.cursor/skills/riml-continue/SKILL.md`

## One-paragraph status

We are amortizing ReNO-style initial-noise optimization for frozen SD-Turbo on T2I-CompBench-style prompts. The four-reward teacher clearly beats random initial noise on audited held-out Disentangled BLIP-VQA (**0.7427** vs **0.6135**). Learned mappers M1/M2 sit **below** random (**0.5890 / 0.5881**). Supervised latent-MSE paths collapse to identity; ImageReward-only TTO raises IR without reliable attribute binding. **Latest diagnostic (2026-12-02):** BLIP slot-product BoN rerank finished on **all 15** Phase-A gate prompts — **14/15**↑, mean Δ **+0.362** (bird/bear +0.868); see root README § Latest improvement research and `artifacts/reports/blip_rerank_merged_2026-12-02/REPORT.md`. That is **not** Equal-cat. Open goal remains sealed Equal-cat BLIP-VQA &gt; **0.6135**. Phase A joint 50-point ReNO gate notebook is ready but **not pushed** while GPU remaining is **0.00h** until **2026-12-05**.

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

## Local enhancement evidence (2026-12-02; **not** Equal-cat)

- Noun-min CLIP BoN: gate **15/15**↑, mean Δ **+0.032**. IR BoN often anti-binds.
- Local BLIP slot product (5 pairs): **5/5**↑, mean Δ **+0.308**.
- BLIP-rerank BoN merged (4): mean Δ product **+0.523** (bird **+0.868**, tin **+0.439**, volcano **+0.353**, wallet **+0.434**). Reports under `artifacts/reports/blip_rerank_*` and `clear_feat_gallery_2026-12-02/`.
- Dec5 add-on: multi-seed joint finals → noun-min / BLIP product pick — `src/gate_post_joint_rerank.py`, `artifacts/gate_post_joint_rerank_plan_2026-12-02.json`.
- Caveat: wallet BLIP-rr can score “glass window” via ID-window plastic; still Read for true window.

## What to do next (ordered)

1. Run `src/riml_goal_status.py` and read `artifacts/push_reno_gate_when_quota/status.json`.
2. Poll `artifacts/kaggle_accounts/kaggle_as.sh primary quota`.
3. If GPU remaining is **0**: do not push kernels. Optional offline work only (noun-min / BLIP-rerank BoN, report sync). Append to durable log.
4. If GPU remaining **&gt; 0** and `pushed=false`:
   - Push `notebooks/kaggle_short_reno_gate` (50-pt joint ReNO). Follow `notebooks/kaggle_short_reno_gate/README.md`.
   - Prefer K-seed joint on `REQUIRED_NOUN_IDS` then noun-min/BLIP rerank (`gate_post_joint_rerank` plan).
   - Download outputs; run score analyzers; **Read** bird / square tin / volcano best PNGs.
   - Only if noun gate passes: proceed to equal-cat 180 + BLIP follow-on.
   - After gate session idle: texture resume shards for 29 missing pairs.
5. Sync report claims only after measured numbers exist.

## Credentials / large files

- Decrypt keys: `bash secrets/restore_credentials.sh` (password in `secrets/README.md`).
- What GitHub omitted and how to re-download: `artifacts/LARGE_FILES_NOT_IN_GIT.md` and root `README.md` § “What is / is not on GitHub”.
- Do not commit decrypted plaintext tokens.

## Do not do

- Push while GPU remaining is 0.00h.
- Push IR-only priority kernel as Phase A.
- Promote MSE≈identity checkpoints.
- Treat IR↑, CLIP↑, or noun-min BoN as Equal-cat BLIP.
- Load a second local SD-Turbo while a long MPS TTO still holds unified memory (if any).
- Commit decrypted credentials or paste tokens into new files/chats.

## Key measured numbers (pinned)

See root `README.md` and `artifacts/kaggle_vqa_v9_primary/vqa_summary.json`.

Partial export residuals: within-prompt Δ cosine ~0.01; identity val MSE 0.041105; M2 best +0.23%.  
IR-TTO v2 mean ΔIR ~+0.91; amortize holdout −10.1%.

## Chat / transcript map

Compact narrative: `CONVERSATION_COMPACT.md`.  
Full JSONL under agent-transcripts (IDs in skill `reference.md`). Cite chats as `[title](uuid)`.

## Preference reminders (from AGENTS.md)

Multi-agent critique loops; real Kaggle GPU when available; official BLIP-VQA only for alignment claims; five truthful LaTeX variants; continuous durable logging; pin ReNO semantics/hashes; user has authorized the research approach — do not stall on speculative permission guesses.
