# Research synthesis — best vs worst binding (Idea A live campaign)

**Role:** Researcher critique of measured clear-feat behavior.  
**Snapshot anchors:** `../status.json` (≈1289 Tier-A successes / 2856 attempts at write time), `../eval/persistence_report.json` (`verdict: supported`, still `not_equal_cat_blip: true`), `../read_audit_majors_2026-12-03.json` (28 audits: **10 PASS / 7 SOFT-PASS / 11 FAIL-CLOSED** → Tier-B PASS+SOFT **17**).  
**ML Engineer cluster tables:** not present under `analysis/` at write time — synthesis built from `ledger.jsonl` + Read audit + prior packs.  
**Honesty:** Tier A = local BLIP slot-product Δ vs identity. Tier B = agent Read of required nouns/attrs. Sealed Equal-cat Disentangled BLIP-VQA **not measured**; do **not** claim > **0.6135**.

---

## Metric tiers (do not collapse)

| Tier | What it is | Authoritative artifact | Promotion power |
|------|------------|------------------------|-----------------|
| **A** | BLIP-rr `delta_blip_vs_identity` + slot floors | `ledger.jsonl`, `status.json` | Labels / scale only |
| **B** | Human/agent visual Read of required nouns | `read_audit_majors_2026-12-03.json`, prior `artifacts/reports/clear_feat_validated_read_2026-12-02/summary.json` | Binding claim before Equal-cat |
| **Sealed** | Official CompBench Disentangled BLIP-VQA Equal-cat mean | `artifacts/kaggle_vqa_v9_primary/vqa_summary.json`; staging `../EQUAL_CAT_STAGING.md` | Project gate (> **0.6135**) |

Persistence gates in `../EVAL_PERSISTENCE_PROTOCOL.md` can be **supported** for Tier A (current: train major rate ≈0.287, val ≈0.282) without any Equal-cat score.

---

## What “best” binding looks like (evidence-backed WHY)

### Pattern B1 — Distinct, frequent co-objects with separable colors (Tier B PASS)

**Examples (Read PASS):**

| id | text | Δ (Tier A) | Evidence |
|----|------|------------|----------|
| `color_val:124` | brown cup + blue elephant | 0.899 | `read_audit_majors_2026-12-03.json` — identity wrong cup color; pick fixes both slots |
| `color_val:50` | green apple + blue backpack | 0.860 | same audit — identity swapped backpack color; pick recovers |
| `color_val:194` | yellow tomato + red pepper | 0.795 | both produce clearly |
| `color_val:145` | green bus + yellow tree | 0.799 | large rigid objects, high visual prior |
| `texture_val:72` | rubber tire + plastic bottle | 0.820 | Read PASS; also gate-15 prior in `blip_rerank_merged_2026-12-02/summary.json` |
| `color_train:437` | green shirt + blue tie | 0.961 | clothing pair; identity product very low → large Δ |
| `color_train:407` | red umbrella + yellow raincoat | 0.951 | same “easy identity failure → BoN recovery” |

**Why (mechanistic, source-linked):**

1. **SD-Turbo prior favors common object+color pairs.** BoN N=8 already samples a frame where both nouns exist; CLIP shortlist keeps noun presence; BLIP product rewards correct attribute questions. Matches CompBench motivation that compositional failures are attribute–object misbinding, not total image collapse ([Huang et al., T2I-CompBench / CompBench++, arXiv:2307.06350](https://arxiv.org/abs/2307.06350); literature pin in `research/literature/literature-review.md`).
2. **Easy Tier-A majors often have near-zero identity product.** Ledger scan: **157** successes with identity `blip_product < 0.05` and Δ > 0.5 (e.g. `color_train:0` green bench + red car, Δ≈0.959; `color_train:437`). Selection recovers a mode the single identity seed missed — classic Best-of-N, not a learned mapper.
3. **Template syntax helps the scorer.** Stock `a {adj} {noun} and a {adj} {noun}` parses cleanly into two slots (`slots_source: derived`, n≈2704, success rate ≈0.475). Sentence prompts succeed far less often (≈0.30 vs ≈0.49 on templates) — slot recovery is incomplete, not “harder physics.”

### Pattern B2 — Capacity matters for rare co-subjects (bird)

| Run | id | N | Tier A Δ | Tier B |
|-----|-----|---|----------|--------|
| Campaign Idea A | `color_val:136` | 8 | 0.738 | **FAIL-CLOSED** (bear+bear; no clear bird) |
| Amplify probe | `color_val:136` `amplify_n32_ideaA` | 32 | 0.289 | **PASS** (clear brown bird + blue-tinted bear) |
| Prior laptop / gate | same prompt | 32 | up to ~0.868 product Δ | PASS in `clear_feat_validated_read_2026-12-02` / merged gate-15 |

**Why:** Missing-subject failure is a known T2I pathology (Attend-and-Excite motivation; [Chefer et al., arXiv:2301.13826](https://arxiv.org/abs/2301.13826), cited in `research/literature/literature-review.md`). BLIP can still assign high “is there a brown bird?” probability to fur blobs → **Tier A lies**. Larger N increases chance a true bird appears; Read, not Δ magnitude, is the kill switch. Same mode on `color_val:135` (Δ 0.831, FAIL-CLOSED, no bird).

---

## What “worst” binding looks like (evidence-backed WHY)

### Pattern W1 — Metric success, wrong or missing noun (Tier A↑ / Tier B FAIL)

| id | text | Δ | Read failure mode |
|----|------|---|-------------------|
| `color_val:136` N=8 | brown bird + blue bear | 0.738 | bird absent; bear duplication |
| `color_val:135` | brown bird + blue bear | 0.831 | same |
| `color_val:174` | gray cat + black mouse | 0.880 | mouse = blob |
| `color_val:19` | red cake + blue suitcase | 0.817 | “cake” = meat/brick slab |
| `color_val:51` | blue apple + green backpack | 0.794 | **attribute swap** (blue backpacks + green apples) |
| `color_val:198` | black piano + white bench | 0.794 | piano not black |
| `shape_val:8` | pentagonal speed-limit + pyramidal paperweight | 0.935 | glyph/hex vs required shapes |
| `shape_val:14` | cylindrical candle + pentagonal holder | 0.899 | holder not pentagonal |
| `shape_val:96` (ledger) | big elephant + small cricket | 0.0 | prior Read pack FAIL-CLOSED cricket false positive |

**Why:**

1. **BLIP-VQA product is a proxy, not ground truth.** CompBench authors report metric–human correlation for Disentangled BLIP-VQA, but do not claim per-image infallibility (`literature-review.md`). Local slot-product inherits that gap; cricket/volcano decomp packs already falsified “Δprod ⇒ object present” (`clear_feat_validated_read_2026-12-02/summary.json`).
2. **Fine shape adjectives are weakly grounded in one-step SD-Turbo.** Ledger: `pentagonal*` success ~51/107; Read still FAIL on high-Δ majors (`shape_val:8`, `:14`). Geometric precision ≠ color of large objects.
3. **Swap wins score both color questions poorly but can still beat a worse identity** — `color_val:51` is the canonical anti-pattern for promotion.

### Pattern W2 — Hard gate nouns still weak under N=8 Idea A

| id | slots | Ledger outcome | Prior / literature link |
|----|-------|----------------|-------------------------|
| `shape_val:181` volcano | `ATTRIBUTE_SLOTS` pyramidal mountain / conical volcano | Δ **0.0**, fail | Aug-prompt SOFT-PASS only in prior pack; decomp FAIL-CLOSED twin peaks |
| `shape_val:96` cricket | elephant / cricket | Δ **0.0** | Aug + decomp both FAIL-CLOSED (wrong object / false positive) |
| `shape_val:83` square tin | round cookie / square tin | Δ **0.550**, Tier A major; **Tier B not re-audited in this 28** | Prior N=32 tin Read PASS candidate |

**Why Idea B is narrow:** volcano benefits from **generation-text** that forces crater/cone geometry while **scoring original slots** (`PARALLEL_IDEA_RANKING.md`, `blip_rerank_volcano_augprompt_n24_2026-12-02`). Cricket aug raises BLIP while depicting a stick/humanoid — kill criterion already recorded.

### Pattern W3 — Coverage bias masquerading as category difficulty

From `eval/persistence_report.json` / ledger:

| split:cat | attempts (≈) | success rate |
|-----------|--------------|--------------|
| val:color | 300 | ~0.39 |
| val:shape | 85 | ~0.53 |
| **val:texture** | **5** | **0.20 (n too small)** |

Tier-A “persistence supported” is **color/shape-dominated**. Texture_val is not yet a fair persistence claim. Only `texture_val:72` is a Read PASS among those five attempts; `texture_val:15/30/207` remain flat under N=8.

### Pattern W4 — Slot-floor near-misses (not visual failures)

**316** fails with Δ ≥ 0.05; among those with recorded `best.blip_slots`, **100%** have `min(slot) < 0.55` (`slot_min` kill). Example: `shape_train:503` giraffe/mouse Δ 0.465, min_slot 0.488. These are **threshold**, not “BoN cannot help” — distinct from W1 Read fails.

### Pattern W5 — Audit hygiene risk (do not treat as binding science)

`texture_train:161` ledger text is **“a wooden door and a glass bottle”** (Δ 0.958), but the Read note claims **rubber band / metallic desk lamp** while describing a wooden door + glass bottle. Likely **wrong prompt attached to the audit row** → FAIL-CLOSED may be invalid. Needs ML Engineer reconciliation before citing as a worst case.

---

## Link to settled falsifications (repo, not invented)

| Claim | Status | Path |
|-------|--------|------|
| Latent-MSE / HyperNoise-style supervised map ≈ identity; M1/M2 Equal-cat **0.5890 / 0.5881** < random **0.6135** | Settled kill | `artifacts/kaggle_vqa_v9_primary/vqa_summary.json`, `.cursor/skills/riml-continue/SKILL.md`, `research/notes/agent-handoff/HANDOFF.md` |
| ImageReward-only TTO raises IR, fails binding | Settled kill | `LAPTOP_GPU_CONTINUE.md` / HANDOFF |
| ReNO teacher *can* beat random on Equal-cat when run as joint reward TTO | Author + project teacher ref **0.7427** | ReNO [arXiv:2406.04312v2](https://arxiv.org/html/2406.04312v2); project VQA summary — **not** what Idea A measures |
| HyperNoise amortizes reward-tilted noise for SD-Turbo | Prior art (different objective) | [Noise Hypernetworks](https://arxiv.org/html/2508.09968); project MSE imitation ≠ HyperNoise training |

**Research implication:** Idea A is a **selection** amplifier for binding-friendly modes, not a replacement for ReNO teacher or Equal-cat. Best cases show BoN+BLIP can surface correct bindings when the generator occasionally emits them; worst cases show the same loop can certify false bindings — exactly why Read and sealed Equal-cat remain mandatory.

---

## Competing hypotheses (falsifiable)

| ID | Hypothesis | Supports if | Kills if |
|----|------------|-------------|----------|
| H1 | Tier-A majors on template color prompts mostly = identity-mode recovery | Easy-win stratum stays large; Read PASS rate high on that stratum | Read FAIL rate high on easy Tier-A majors |
| H2 | Rare-noun failures are capacity-limited (N), not scorer-limited | N=32 flips bird-like Read FAIL→PASS more than attr-decompose | N=32 still FAIL; decomp Read PASS on held-out seed |
| H3 | Fine shape / tiny second object failures are generator+scorer joint | Shape Read FAIL persists at N=32; aug helps volcano only | Shape Read PASS cluster without aug |
| H4 | Sentence-prompt underperformance is slot-parse, not generation | Parse fix raises sentence success toward template without N change | Parse fix no yield; N=32 needed |
| H5 | Val texture will match train texture major rate once sampled | Front-loaded texture_val ≥30 attempts → major rate ≳0.20 | texture_val major rate ≪ train after ≥30 attempts |

---

## Bottom line for orchestrator

- **Best:** large, common, color-distinct co-objects; low identity product; clean two-slot templates; some texture pairs (tire/bottle).  
- **Worst:** missing rare nouns (bird/mouse/cricket), fine polygons, attribute swaps, volcano under plain Idea A — high Tier A Δ is **insufficient**.  
- **Open risk:** texture_val under-sampling; one mislabeled Read row; sealed Equal-cat still untouched.
