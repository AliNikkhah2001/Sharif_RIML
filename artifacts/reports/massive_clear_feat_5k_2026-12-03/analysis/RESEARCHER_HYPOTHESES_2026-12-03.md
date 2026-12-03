# Researcher: falsifiable hypotheses for hard-cluster lifts

**Role:** Researcher — protocol tweaks only; **do not** stop/restart live Idea A.  
**Grounding:** measured cluster/taxonomy/best-worst/Read artifacts under `massive_clear_feat_5k_2026-12-03/` (snapshot ≈ `2026-12-03T12:01Z`).  
**Dataset pin:** stock CompBench Color/Shape/Texture prompts only; streams resample — **no new prompts**.  
**Honesty:** outcomes are Tier A (BLIP-rr) and/or Tier B (Read). **`not_equal_cat_blip`**. Sealed Equal-cat random **0.6135** is **not** claimed beaten; do **not** fabricate Equal-cat scores as success criteria here.

Companion: `RESEARCHER_CLUSTER_WHY_2026-12-03.md`. Related queue notes: `NEXT_IDEAS_RANKED.md`, `GPU_IDLE_QUEUE.md` (Idea B after A idle).

---

## Shared experimental constraints

- Keep **official CompBench prompt text** for scoring slots unless Idea B explicitly uses **generation overlay** while scoring original slots (prior volcano protocol).
- Prefer **held-out val** or predeclared hard-id panels; do not fish on sealed test.
- Report: attempts, success/major rates, mean Δ, Read PASS/SOFT/FAIL-CLOSED counts — never Equal-cat unless a separate sealed run exists.
- Kill early if infrastructure errors dominate (`runtime_error` already thin=6).

---

## H1 — Raise N on identity-tied / rare-noun fails (capacity)

**Claim:** For prompts currently in `best_equals_identity` or Read FAIL-CLOSED on **missing nouns**, increasing BoN from **N=8 → N=32** (same CLIP shortlist≥4, Idea A) raises (a) Tier-A success or Δ on that id, and/or (b) Tier-B Read PASS rate, without changing the scorer.

**Why (measured):** Taxonomy: `best_equals_identity`=681 dominant. Read: `color_val:136` N=8 FAIL-CLOSED vs amplify N=32 **PASS** (bird present). Top worst list saturates at identity product ≈0.98 — need different samples, not more of the same draw budget if already exhausted, but rare-noun cases specifically benefited from N↑.

**Protocol (after A idle or on non-overlapping device):**
- Panel: ≥15 unique hard ids — mix of (i) Read FAIL-CLOSED majors with rare nouns (bird/mouse/cake class), (ii) `best_equals_identity` with identity_prod ≥0.95 from taxonomy examples.
- Matched seeds: N=8 vs N=32, shortlist=4 (or 8 as secondary arm).
- Primary endpoint: Read PASS+SOFT rate on panel; secondary: Tier-A Δ and whether `best_equals_identity` flips.

**Falsify if:** On the same panel, N=32 Read PASS+SOFT ≤ N=8 **and** Tier-A major_rate does not increase by ≥0.10 absolute (or mean Δ lift < 0.05) after ≥1 attempt per id.

**Does not claim:** Equal-cat > 0.6135.

---

## H2 — CLIP shortlist drops binding-correct rares (ranking bottleneck)

**Claim:** For hard noun/geometry ids, **BLIP-first ranking** (or larger shortlist / skipping CLIP) recovers candidates that CLIP shortlist=4 discards, lifting Tier-B PASS on the same N.

**Why (measured):** Pipeline is CLIP shortlist → BLIP product. Fail class `slot_gate_fail_despite_delta`=334 and FAIL-CLOSED majors with high product suggest product can reward wrong nouns; conversely, if CLIP filters out the only bird/pentagon frame, BLIP never sees it. Seed asymmetry: N=32 bird PASS implies more candidates help — shortlist width is the complementary lever.

**Protocol:**
- Same N (prefer 16 or 32), same prompts as H1 rare-noun subset.
- Arms: (A) CLIP shortlist=4 → BLIP (baseline Idea A); (B) CLIP shortlist=8 → BLIP; (C) BLIP-all or BLIP-top-N without CLIP (compute-limited: subsample if needed).
- Endpoint: fraction of runs where required noun is Read-present in the **selected** frame; secondary: selected vs oracle-best-by-Read among all N.

**Falsify if:** Arm C/B do not beat Arm A on Read noun-presence by ≥15 pp on ≥12 matched ids (McNemar or paired bootstrap; fail-closed if n too thin).

**Does not claim:** Equal-cat scores.

---

## H3 — Min-slot / reject single-slot wins (scoring objective)

**Claim:** Replacing (or constraining) product ranking with **min(slot_i)** selection — or requiring all slots ≥ slot_min for success — reduces Tier-A “majors” that are Read FAIL-CLOSED, and raises Tier-B PASS among declared successes, especially on color_val and shape geometry.

**Why (measured):** `slot_gate_fail_despite_delta`=334 + `slot_gate_fail`=110. Top-Δ FAIL-CLOSED cases (`color_train:98` book→log, `shape_val:8` glyph, `color_val:51` attribute swap, `color_train:273` car color split) are consistent with product rising while one binding fails.

**Protocol:**
- Offline re-rank existing `generated/*/k*.png` where available (no GPU campaign restart): compute per-slot BLIP; select by min-slot vs product.
- Compare Read on paired picks for ≥20 audited majors that were FAIL-CLOSED or SOFT under product.
- Online micro (post-A): same N/shortlist, success rule = min-slot ≥ threshold **and** Δ_min-slot ≥ δ.

**Falsify if:** Min-slot selection does not increase Read PASS among re-picked frames vs product picks on the FAIL-CLOSED major subset (paired), **or** collapses Tier-A success_rate below 0.15 on a ≥100-attempt val subsample (too harsh / useless).

**Does not claim:** Equal-cat.

---

## H4 — Color transfer gap is parser + sentence mix (not “color hard forever”)

**Claim:** Color’s val−train success gap (**−0.0501**) is driven disproportionately by `cannot_derive_slots` / sentence prompts; expanding `derive_slots` for stock CompBench sentence forms (no new prompts) raises color **completed** success_rate and shrinks the transfer gap by ≥2 pp on a matched val resample.

**Why (measured):** `cannot_derive_slots`=144 with **color=125**, texture=19, shape=0. Val color success 0.3933 vs train 0.4435. Worst/sentence examples: toilet/cat, truck/dog, cabinets/dog. NP two-slot color dominates Read PASS majors.

**Protocol:**
- Enumerate the 144 error prompt_ids; implement parser coverage for those **existing** strings only.
- Re-queue only previously errored keys (watchdog path already noted in cluster MD).
- Endpoint: color error_rate ↓; color val success_rate on post-fix attempts ≥ train color − 0.03 (gap shrink).

**Falsify if:** After covering ≥90% of the 144 ids, color val success remains ≤0.40 **and** the dominant remaining fails are still `best_equals_identity` / slot-gate (parser was not the binding constraint).

**Does not claim:** Equal-cat; does not author new prompts.

---

## H5 — Idea B aug-prompt overlay for twin-geometry / volcano-like shape fails

**Claim:** For shape ids with Read FAIL-CLOSED or saturated identity on **fine geometry** (pentagonal/pyramidal/conical/volcano class), **generation-text overlay** (Idea B) that forces geometric cues, while **scoring original CompBench slots**, raises Read PASS or slot separation vs plain Idea A at matched N — without changing the prompt set used for evaluation.

**Why (measured):** `shape_val:8`, `shape_val:14` FAIL-CLOSED despite Δ≈0.90; worst list packed with pyramidal/diamond/teardrop compounds; prior volcano aug-prompt report (`blip_rerank_volcano_augprompt_n24_2026-12-02`) already showed separation lift with fail-closed kill criteria for cricket-like misuse. Queue docs already rank Idea B after A idle.

**Protocol (GPU only when Idea A releases CUDA):**
- Narrow panel ≤10 stock shape ids (include `shape_val:8`, `:14`, `:79`, `:181` if present; volcano if in panel).
- Arm A: plain prompt N=24–32; Arm B: overlay gen prompt, score original slots (`configs/attribute_slots_overlay.json` pattern).
- Endpoint: Read PASS+SOFT; kill if BLIP↑ but Read shows wrong object class (stick/humanoid cricket-style).

**Falsify if:** Arm B Read PASS+SOFT ≤ Arm A on the panel **or** any id trips the wrong-object kill (promote-scorer / fail depiction).

**Does not claim:** Equal-cat; not a license to expand CompBench with authored prompts.

---

## Priority order (research recommendation)

| Order | Hypothesis | Hard cluster targeted | GPU? |
|------:|------------|----------------------|------|
| 1 | **H3** min-slot re-rank | Metric–Read gap / slot_gate classes | Offline first |
| 2 | **H4** slot parser | Color transfer −5.0 pp + 144 errors | CPU |
| 3 | **H1** N=32 | Identity-tied + bird-like rares | After A idle |
| 4 | **H2** shortlist / BLIP-first | CLIP dropouts | Paired with H1 |
| 5 | **H5** Idea B overlay | Shape geometry / volcano | After A idle; ≤2% overlay budget per prior ranking |

---

## Explicit non-hypotheses (do not run as “wins”)

- Claiming campaign success_rate ≈ Equal-cat or beating **0.6135** from these numbers.
- Authoring new prompts to “fix” clusters.
- Restarting MSE / HyperNoise / IR-only TTO amortization (settled falsifications in `HANDOFF.md`).
- Stopping the live Idea A flocked campaign to A/B test mid-run.
