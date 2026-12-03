# Ranked parallel interventions (do not replace Idea A)

**Constraint:** Live Idea A campaign (`massive_clear_feat_campaign.py`, streams=6, N=8, shortlist=4) must keep the CUDA SD path. Parallel work = **CPU/analysis**, **queued GPU probes after A idle**, or **non-overlapping devices** — never kill/restart the flocked campaign process.  
**Context:** `../PARALLEL_IDEA_RANKING.md`, `../status.json`, `research/notes/massive_clear_feat_5k_plan_2026-12-03.md`, synthesis `RESEARCH_SYNTHESIS_BEST_WORST.md`.  
**Sealed gate unchanged:** Equal-cat > **0.6135** not claimed.

Ranks = research priority for **parallel** bandwidth, not a replacement of Idea A mainline quota (~92% matrix).

---

## Rank table

| Rank | Idea | Parallel with A? | GPU risk | Priority driver |
|-----:|------|------------------|----------|-----------------|
| 1 | **Val texture front-load wave** | Yes (schedule next A batch / separate low-stream job when A pauses) | Medium if concurrent | Persistence currently color-heavy; texture_val n=5 |
| 2 | **Idea D — N=32 amplify on Read FAIL-CLOSED bird-like** | Yes as **offline probe** (A idle or second GPU) | High if concurrent | N=8 bird FAIL → N=32 PASS already measured |
| 3 | **Idea B — aug-prompt narrow (volcano / twin-geometry)** | Yes, overlay-only ≤2% | Medium | Prior SOFT-PASS; plain A Δ=0 on `shape_val:181` |
| 4 | **Slot-parse repair + sentence-prompt audit** | Yes, **CPU-first** | Low | Sentence success ≈0.30 vs template ≈0.49 |
| 5 | **Read-audit hygiene + Tier-B panel expansion** | Yes, CPU/agent | None | Mislabel `texture_train:161`; shape tin unread |
| 6 | **Idea C — attr-decompose on hard-noun stratum** | After A plateau; never default | Medium | Recovers some cases; cricket false-positive kill |
| 7 | **Equal-cat staging → live score after 2026-12-05** | Parallel prep now; score when quota | Kaggle T4 | Project gate; dry_run_ok already |

Killed controls (do not parallel-promote): MSE/HyperNoise mappers, IR-only TTO/BoN, cricket-aug as success path (`METHOD_KILL_CRITERIA.md`).

---

## 1. Val texture front-load (persistence completion)

| Field | Content |
|-------|---------|
| **Hypothesis (H5)** | Undersampling, not texture impossibility, drives weak val:texture stats. With ≥30 texture_val attempts under frozen Idea A, major_rate will approach train texture (~0.28). |
| **Kill criterion** | After ≥30 texture_val attempts (same N/shortlist/idea), major_rate < 0.10 **or** mean Δ < 0 **or** 100% Read on texture_val successes FAIL-CLOSED → pause “texture persists” language; open B/C only for documented hard ids. |
| **Compute cost** | ~30–90 prompt attempts × ~10.5 s ≈ **5–16 min** wall if inserted into A; prefer draining a texture_val shard when A finishes current color_train block — **do not** add a second SD process now. |
| **Expected artifact** | `eval/persistence_report.json` with texture_val attempts ≥30; `analysis/TEXTURE_VAL_WAVE.md`; optional Read sheet for every texture_val success. |

---

## 2. Idea D — N=32 amplify on bird-like Read FAIL-CLOSED

| Field | Content |
|-------|---------|
| **Hypothesis (H2)** | Missing-noun Tier-B failures are **capacity-limited**. N=32 (CLIP shortlist ≥4–8) recovers required nouns more often than N=8 without changing the scorer. Seed evidence: `color_val:136` N=8 FAIL-CLOSED vs `amplify_n32_ideaA` PASS in `read_audit_majors_2026-12-03.json`. |
| **Scope** | Fixed list: `color_val:135`, `color_val:136`, other bird/mouse/cake FAIL-CLOSED ids from audit; optional tin `shape_val:83` for Tier-B confirmation. |
| **Kill criterion** | On ≥5 bird-like FAIL-CLOSED prompts, N=32 Read PASS+SOFT rate **≤ N=8** rate **or** still 0 clear required-noun PASS → stop amplifying; escalate to B/C or accept generator limit. |
| **Compute cost** | ~4× campaign wall per prompt (N=32 vs 8); laptop prior ~28–30 s/prompt. **Batch of 8 ids ≈ 4–8 min** if exclusive GPU; **defer while streams=6 Idea A holds CUDA**. |
| **Expected artifact** | `../amplify_n32/READ_FAILCLOSED_WAVE.md` + per-id sample dirs; append audits to `read_audit_majors_*.json` with `"run":"amplify_n32_ideaA"`. |

---

## 3. Idea B — aug-prompt narrow (volcano-like)

| Field | Content |
|-------|---------|
| **Hypothesis** | Twin-geometry / volcano failures need **generation-text** that forces distinct crater/cone while **scoring original CompBench slots** (prior sep 0.50→0.70 SOFT-PASS). Plain Idea A on `shape_val:181` is Δ **0.0**. |
| **Scope** | Overlay ids only (`configs/attribute_slots_overlay.json` / EXPERIMENT_MATRIX ≤2%): start `shape_val:181`; do **not** expand to cricket. |
| **Kill criterion** | Metric↑ with Read wrong-object (cricket-style) → kill that overlay id permanently; if volcano Read still FAIL after N≥24 aug → defer to joint ReNO gate, not more aug quota. |
| **Compute cost** | Single-id N=24–32 aug ≈ **1–2 min** exclusive GPU; safe as post-A microprobe. |
| **Expected artifact** | `../ideaB_volcano_overlay/summary.json` + Read note; link prior `artifacts/reports/blip_rerank_volcano_augprompt_n24_2026-12-02/`. |

---

## 4. Better slot parse / sentence-prompt recovery

| Field | Content |
|-------|---------|
| **Hypothesis (H4)** | Sentence-like prompts (~540 attempts, success ≈0.30) underperform templates (~0.49) primarily from **slot derivation** (long phrase slots e.g. near-miss `texture_train:594`), not SD failure. |
| **Method** | Offline: spaCy noun-chunk align to CompBench-style attr+noun pairs; strengthen overlay; unit tests on sentence bank. No GPU required for parser tests. |
| **Kill criterion** | After parser deploy, next 100 sentence attempts success rate still < 0.35 → abandon parser-as-cause; treat as generation hardness. |
| **Compute cost** | Engineer hours + CPU; campaign can keep `derived` until A/B test streams tagged `slots_source=parser_v2` (only when safe). |
| **Expected artifact** | `analysis/SLOT_PARSE_DIAGNOSTICS.md` (confusion: derived vs overlay vs spaCy); patched overlay JSON; before/after sentence success table from ledger. |

---

## 5. Read-audit hygiene + Tier-B expansion (non-GPU)

| Field | Content |
|-------|---------|
| **Hypothesis** | Some FAIL-CLOSED rows are **label errors** (e.g. `texture_train:161` audit text ≠ ledger text); tin/gate nouns lack fresh Tier-B in this wave. |
| **Kill criterion** | N/A as method; process kill = refusing to cite Tier B until `prompt_id`↔`text`↔image paths checksum-match ledger. |
| **Compute cost** | Agent/human time only. |
| **Expected artifact** | Corrected audit JSON entry; Tier-B panel for `shape_val:83`, top-20 val majors by Δ stratified color/shape/texture. |

---

## 6. Idea C — attr-decompose (conditional)

| Field | Content |
|-------|---------|
| **Hypothesis** | When compound slots are ambiguous, secondary per-attribute questions recover Read-pass on held-out seeds (mouse/rug/tin prior pack). |
| **Kill criterion** | Any decomp top frame with Δprod large + Read missing required noun (cricket pattern in `clear_feat_validated_read_2026-12-02/summary.json`) → kill C as **primary**; keep as diagnostic only. |
| **Compute cost** | Extra BLIP questions per candidate; moderate CPU BLIP, light GPU if regenerating. |
| **Expected artifact** | `../ideaC_hardnoun_probe/summary.json` with **paired** decomp Δ and Read verdict; never count toward 5k unless Read PASS and tagged. |

---

## 7. Equal-cat staging → score after 2026-12-05

| Field | Content |
|-------|---------|
| **Hypothesis** | Official Equal-cat on sealed 180-pair grid is the only path to clear random **0.6135**; local Tier A/B cannot substitute (`EQUAL_CAT_STAGING.md` dry_run_ok). |
| **Kill / fail-closed** | Any claim of Equal-cat from laptop BLIP-rr; dry-run without scoring; IR-only or MSE mapper “as Equal-cat proxy.” |
| **Compute cost** | Prep: **0 GPU** (already dry_run_ok). Live: Kaggle/CUDA Equal-cat follow-on hours (separate from Idea A laptop). |
| **Expected artifact** | `artifacts/equal_cat_blip_vqa_followon/` scored summary with category means; update README only if mean measured. |

---

## Explicit non-goals while A runs

- Do not raise campaign N to 32 globally mid-flight (throughput/ETA regression; matrix already deferred D).  
- Do not start MSE/M2 training from these labels.  
- Do not treat persistence `supported` as Equal-cat clearance.

---

## Suggested parallel schedule

```
Now (CPU):     #5 Read hygiene + #4 slot-parse diagnostics
When A idle:   #1 texture_val wave (same Idea A binary, filtered ids)
Then GPU micro:#2 bird-like N=32 wave → #3 volcano Idea B
After Dec 5:  #7 Equal-cat live if GPU quota; keep A labeling if still short of 5k
Idea C:        only if #2 fails on mouse/tin-like and A train yield still healthy
```
