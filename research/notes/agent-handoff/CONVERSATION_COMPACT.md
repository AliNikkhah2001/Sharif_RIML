# Compacted conversation history

Agent-readable timeline of the main Cursor chats for this project. Full transcripts live under:

`/Users/alinikkhah/.cursor/projects/Users-alinikkhah-Documents-02-Research-Labs-RIML-Sharif-Intro/agent-transcripts/`

Cite as `[title](uuid)`. Compaction segments (huge) exist under each chat’s `compaction/` folder.

**Redaction:** historical messages pasted API tokens / keys. Those values are **omitted here**. Use `~/.kaggle` and account wrappers; rotate any token that was ever pasted into chat if the repo goes public.

---

## Chat index

| UUID | Title | Span | Role |
|------|-------|------|------|
| [a88bb9c7-bd26-4af1-abef-5f2da467f648](a88bb9c7-bd26-4af1-abef-5f2da467f648) | Research project setup | 2026-11-19 → 2026-12-02 | Founding swarm: brief, literature, Kaggle, teacher, mappers, reports, parallel ideation |
| [9719a601-8bd4-4233-aaa9-866705f664b8](9719a601-8bd4-4233-aaa9-866705f664b8) | Model validation research | 2026-12-01 → 2026-12-02 | Improvement campaign, TTO, IR-vs-binding, Dec-5 gate, M2 falsification |
| [5419112c-0143-4431-b60c-e17029c897dc](5419112c-0143-4431-b60c-e17029c897dc) | Project location and README | 2026-12-02 | Locate repo, set GitHub remote, results README, this handoff |
| Older / sibling chats | e.g. 49bda937…, 288ee151… (SearchConversations) | late Nov | Report fill-in / Kaggle queue status echoes; may live outside current transcript root |

Compaction: `a88bb9c7…/compaction/` segments 000–002 (~1.9M+ turns aggregate); `9719a601…/compaction/segment_000.md`.

---

## Phase 0 — Intake (2026-11-19)

**Chat:** [Research project setup](a88bb9c7-bd26-4af1-abef-5f2da467f648)

User asked for a full multi-agent research swarm (Researcher / ML / Implementation / Report styler / Evaluator), Vast.ai then Kaggle GPU, and the written assignment:

- Learn fast initial noise optimization for SD-Turbo (FP16)
- Teacher: ReNO-style reward optimization
- Mappers M1–M3; T2I-CompBench Color/Shape/Texture; official Disentangled BLIP-VQA
- ≤14 GB VRAM framing; 7-day style deliverable; report + repo

Early work: project brief, literature pins, synthetic smoke tests, teacher dataset interchange, mapper scaffolding, report templates. User redirected away from endless local-only loops toward **real Kaggle GPU runs**, parallel notebooks, and continuous logging. User confirmed permissions for the approach — stop blocking on speculative license guesses.

**Outcome:** workspace + agent roles + initial Kaggle workflow code; Vast 2FA blocked as primary venue; Kaggle became primary GPU.

---

## Phase 1 — Teacher + mapper + held-out VQA (late Nov 2026)

Same founding chat (and monitor helpers). Built teacher notebooks, mapper sweeps, held-out imagegen, BLIP-VQA pipeline (vqav9).

**Pinned result (still current baseline):**

- Equal-cat: random **0.6135**, teacher **0.7427**, M1 **0.5890**, M2 **0.5881**
- Mappers ≈ random visually; latent MSE ≈ identity; correction cos ~0.05
- M3 soft-failed (invalid/nonfinite images)
- Five LaTeX report variants filled with measured tables + qualitative panels

User drove: parallel Kaggle sessions, five drifted ideation runs, ≥5h digging, save checkpoints/plots, don’t stop when reports look “done.”

**Outcome:** Teacher works. Offline MSE mappers do **not** beat random on Equal-cat. Goal remains open.

---

## Phase 2 — Improvement campaign + scale (2026-11-29 … 11-30)

Logs: `artifacts/IMPROVEMENT_LOG.md`, pivot note `artifacts/research_method_pivot_hypernoise_v1.md`.

Tried wider/deeper FiLM, cosine/zero-init, category splits, HyperNoise residual, exploratory teacher scale (expscale 180/45 and v2 300/75 plans), OpenRouter **text** prompt pools (images from LLM rejected as unhelpful for z*/text_emb pairs).

**Finding:** single-prompt memorize works; cross-prompt transfer fails. Promote gate MSE ≪ 0.03 never met. Pivot toward short TTO / reward-tilt, not more MSE epochs.

---

## Phase 3 — Dec 1–2 validation chat (2026-12-01 … 12-02)

**Chat:** [Model validation research](9719a601-8bd4-4233-aaa9-866705f664b8)  
**Durable log:** `research/notes/durable-results-log-2026-12-01.md` (many continuation sections)

User: keep inventing architectures / Kaggle / synthetic prompts until validated samples show clear outperformance; status summaries; add IR-vs-binding into the report; bottleneck MLP train/val mismatch report; list hypotheses and run them until a clear feat.

### Measured arc

1. Landed expscale teacher shards (720 train / 151 val; 29 texture val missing). Partial export + residual stats: Δ nearly orthogonal across seeds.
2. Local MPS ImageReward TTO (v2, v3): IR↑; Read shows binding failures (lanterns, missing bird/tin/volcano).
3. Amortize IR targets: in-sample looks good; holdout **loses** to identity.
4. Reward-tilt / delta-weighted M1 / bottleneck MLP / M2 CVAE + K=8: still identity plateau.
5. Staged **joint 50-pt** ReNO gate notebook + equal-cat-180 follow-on + texture resume; GPU **0h** until Dec 5; autopush armed (later launchd KeepAlive).
6. Noun-min CLIP Best-of-N: **clear bird/bear feat** vs IR pick (two bears) — diagnostic only.
7. Goal flags remain `goal_complete=false`, `clears_random_0_6135=false`.

### User intents (paraphrased)

- Don’t stop at “pending evidence” when Kaggle is available.
- Sync discoveries into the LaTeX report with samples.
- Prefer joint ReNO over IR-only for CompBench binding.
- Keep watching quota and push when GPU returns.

---

## Phase 4 — README + remote + handoff (2026-12-02)

**Chat:** [Project location and README](5419112c-0143-4431-b60c-e17029c897dc)

1. Locate project; no remote initially.
2. User set upstream: `https://github.com/AliNikkhah2001/Sharif_RIML.git` (empty public repo).
3. Wrote results-focused root `README.md`.
4. User asked for skills / handoff / compacted history so another agent can continue — this pack.

---

## Standing decisions (do not re-open casually)

| Decision | Rationale |
|----------|-----------|
| Primary venue = Kaggle T4 (disclose vs 14 GB framing) | User choice; Vast 2FA blocked early |
| Primary metric = Disentangled BLIP-VQA | Assignment; CLIP ≠ substitute |
| Fail closed on unverified claims | User + evaluator policy |
| Abandon IR-only as promotion path | IR↑ ≠ binding (measured Reads) |
| Phase A = joint 50-pt gate, not 10-pt | Teacher best indices late (~43–49) |
| Do not push at 0 GPU hours | Quota / cost discipline |
| GitHub remote = Sharif_RIML | User explicit 2026-12-02 |

---

## How a new agent should use transcripts

1. Prefer this compact + `HANDOFF.md` + durable log tail over replaying multi-MB JSONL.
2. If needed, search transcripts for a specific prompt_id or kernel slug.
3. For compaction dumps, start from `compaction/INDEX.md` then skim segment tails.
4. Never copy secrets from JSONL into new files or commits.
