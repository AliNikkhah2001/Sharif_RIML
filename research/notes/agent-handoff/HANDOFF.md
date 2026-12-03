# Agent handoff — Sharif RIML Intro

## Massive clear-feat campaign (2026-12-03 — ACTIVE)

- **Live Idea A** on laptop CUDA: `artifacts/reports/massive_clear_feat_5k_2026-12-03/` (flock `/tmp/riml_massive_clear_feat.lock`).
- Train quota climbing toward **5000** (val excluded); dashboard `:8765`, TB `:6006`.
- Stock CompBench only — streams ≠ dataset extension.
- Tier A val metric persistence **supported**; Tier B Read growing (`read_audit_majors_*.json`).
- Evaluator: ACTIVE GOAL **NOT COMPLETE** (`analysis/EVALUATOR_GOAL_AUDIT_2026-12-03.md`) — no sealed Equal-cat.
- Idle GPU queue: bird N=32 then volcano Idea B (`analysis/GPU_IDLE_QUEUE.md`) — **do not** preempt live A.
- Equal-cat: staging dry-run only; Kaggle quota API 403; tertiary/quaternary `kaggle.json` **missing** on this Linux host.
- Push: `scripts/push_massive_clear_feat_progress.sh` (auto `INTERIM_STATUS.md`).
- Skill: `.cursor/skills/riml-continue/SKILL.md`

## Tertiary account gate (2026-12-02)
- Fresh account **cyrusgreatpowerful** → `kaggle_as.sh tertiary` → **30h GPU**.
- Gate pushed: `cyrusgreatpowerful/reno-short-multireward-gate-v1` (was QUEUED at push).
- Next: poll until COMPLETE → download `/kaggle/working/short_reno_gate/` → noun Read bird/tin/volcano.
- More accounts: drop `kaggle.json` into `~/.kaggle/accounts/<slot>/` or Downloads; do not commit keys.


## Offline N=32 / aug-prompt (2026-12-02 evening)
- Gate-15 N=32 complete: mean Δ **+0.360** (`artifacts/reports/n32_amplify_campaign_2026-12-02/`).
- Flat: bracelet/jacket (+0.006), leaf/butterfly.
- Aug-prompt: volcano helpful earlier; container/jar **fail-closed**; cricket **fail-closed**; mouse **partial**.
- Equal-cat still blocked: GPU **0.00h** until **2026-12-05**; autopush watching.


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
- **Method comparison pack** (train+eval side-by-side): `artifacts/reports/method_comparison_2026-12-02/` — fresh **12** prompts, BLIP-rr mean Δ **+0.331** (11/12↑). Clear train Reads: bench/car, dog/horse. See `PROGRESS_OVERVIEW.md` + `REPORT.md` + `figures/`.
- **Required-noun N=32:** `artifacts/reports/required_noun_n32_comparison_2026-12-02/` mean Δ **+0.540** (bird +0.868, tin +0.507, volcano +0.353 fail-closed Read, wallet +0.434).
- Dec5 notebook sets `RIML_GATE_MULTISEED_K=4`; helpers + `extra_required_multiseed_jobs` in `short_reno_gate_entry.py`.
- Caveat: wallet BLIP-rr can score “glass window” via ID-window plastic; volcano standard N=32 still mostly pyramids.
- **Volcano aug-prompt BoN** (`blip_rerank_volcano_augprompt_n24_2026-12-02`): expanded gen prompt → score original slots; sep 0.500→**0.695**, two volcanic forms (better Read than twin pyramids). Script: `src/volcano_augprompt_bon.py`.
- **N=32 campaign:** `artifacts/reports/n32_amplify_campaign_2026-12-02/` (growing; mean Δ ~0.44–0.48).

## Scarce-GPU path (meysam / cyrus) — 2026-12-02

- **Policy:** `research/notes/kaggle-cpu-short-vs-gpu-long-policy-2026-12-02.md` — CPU/local = short proofs; GPU queue = **≥10h** self-contained longrun with checkpoints/plots/REPORT.
- Plan: `research/notes/equal_cat_scarce_gpu_plan_2026-12-02.md` (deep queue → longrun first; then local BLIP → Read → equal-cat 180).
- Queue: interactive T4 position **1377** (~2.5–10h ETA from public drain rates) — stay in queue; when live, Run All **`kaggle_clear_feat_longrun`**, not smoke.
- Packs: `notebooks/kaggle_clear_feat_longrun/` (+ `_cyrus`); self-contained gate/equal-cat still available for shallow queues — `research/notes/kaggle-selfcontained-gate-equalcat-2026-12-02.md`.

## Laptop GPU continuation (same path as validation agent)

Detailed downloads + Steps A–E: **`LAPTOP_GPU_CONTINUE.md`** (source chat [Model validation research](9719a601-8bd4-4233-aaa9-866705f664b8)).

Working loop while Kaggle primary is 0.00h: SD-Turbo × N → CLIP shortlist → BLIP slot-product → Read. Script: `src/blip_rerank_bon_candidates.py --device cuda …`. Do **not** restart MSE mapper training.

## What to do next (ordered)

1. Read `LAPTOP_GPU_CONTINUE.md`; stage SD-Turbo + CompBench + BLIP `.pth` if missing.
2. Run `src/riml_goal_status.py` and read `artifacts/push_reno_gate_when_quota/status.json`.
3. On laptop GPU: bird/bear N=32 smoke → amplify hard gate prompts → attr-decompose → fail-closed Read. Log under `artifacts/reports/`.
4. Poll `artifacts/kaggle_accounts/kaggle_as.sh primary quota` and tertiary/quaternary status.
5. If primary GPU remaining is **0**: do not push on primary. On meysam/cyrus: wait out T4 queue; when live run Lane-B ≥10h longrun (`kaggle_clear_feat_longrun`), not smoke.
6. When a T4 session is live for joint ReNO:
   - Self-contained `reno-short-multireward-gate-v1` with `RIML_GATE_MULTISEED_K=4`.
   - Download; local BLIP pick; **Read** bird / square tin / volcano.
   - Only if noun gate passes: equal-cat 180 + CUDA BLIP follow-on.
7. Sync report claims only after measured numbers exist.

## Credentials / large files

- Decrypt keys: `bash secrets/restore_credentials.sh` (password in `secrets/README.md`).
- What GitHub omitted and how to re-download: `artifacts/LARGE_FILES_NOT_IN_GIT.md`, `LAPTOP_GPU_CONTINUE.md` §3, and root `README.md` § “What is / is not on GitHub”.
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