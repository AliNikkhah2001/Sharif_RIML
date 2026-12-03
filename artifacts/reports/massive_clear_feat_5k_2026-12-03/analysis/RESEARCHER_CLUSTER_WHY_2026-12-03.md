# Researcher: cluster performance & why-patterns

**Role:** Researcher (parallel to live Idea A campaign — do not stop/restart).  
**Snapshot sources:** `PROMPT_CLUSTER_PERFORMANCE.json`, `BEST_WORST_CASES.json`, `FAILURE_TAXONOMY.json`, `read_audit_majors_2026-12-03.json`, `status.json`, `eval/persistence_report.json` (generated ≈ `2026-12-03T12:01Z`; status slightly ahead at `12:02Z`).  
**Metric:** local BLIP slot-product rerank (Idea A: SD-Turbo×N → CLIP shortlist → BLIP). **`not_equal_cat_blip=true`**. Do **not** compare campaign rates to sealed Equal-cat random **0.6135**. Tier A ledger success ≠ Tier B Read.

---

## Dataset fact (pinned)

We use **existing stock T2I-CompBench Color/Shape/Texture prompts only** (`color|shape|texture_{train,val}.txt`). Idea A streams (configured N=8 × up to 6 streams) are **parallel sampling lanes over the same prompt set** — **not** a dataset extension. **No new prompts were authored** for this campaign.

Observed stream mix at analysis time: stream0=2653, stream1=343, stream2=7 (streams 3–5 not yet in ledger).

---

## 1. Cluster yield (category × split)

From `PROMPT_CLUSTER_PERFORMANCE.json` → `yield_table` (ledger rows **3003**):

| split | category | attempts | successes | majors | success_rate | major_rate | mean Δ (completed) |
|-------|----------|---------:|----------:|-------:|-------------:|-----------:|-------------------:|
| train | color | 1150 | 510 | 338 | **0.4435** | 0.2939 | 0.2249 |
| train | shape | 700 | 313 | 199 | **0.4471** | 0.2843 | 0.1682 |
| train | texture | 718 | 351 | 201 | **0.4889** | 0.2799 | 0.1827 |
| train | ALL | 2568 | 1174 | 738 | **0.4572** | 0.2874 | 0.1966 |
| val | color | 300 | 118 | 81 | **0.3933** | 0.2700 | 0.1890 |
| val | shape | 85 | 45 | 28 | **0.5294** | 0.3294 | 0.2136 |
| val | texture | 50 | 24 | 17 | **0.4800** | 0.3400 | 0.2381 |
| val | ALL | 435 | 187 | 126 | **0.4299** | 0.2897 | 0.1999 |

**Within-train ranking (success_rate):** texture (0.4889) > shape (0.4471) ≈ color (0.4435).  
**Within-val ranking:** shape (0.5294) > texture (0.4800) > color (0.3933).  
`n_thin=false` for all six category×split cells above (val texture n=50 is above the thin gate used by the analyzer).

**Error mix:** `cannot_derive_slots`=144, `runtime`=6, `none`=2853. Slot-parse errors concentrate in **color** (125) and **texture** (19); **shape has 0** slot-derive errors in this snapshot.

**Delta buckets (all rows):** `0_to_0.05`=1158, `0.05_to_0.20`=678, `0.20_to_0.50`=618, `ge_0.50`=399, `null`=150 (errors). Large mass sits below the success Δ floor — identity-tied or weak-Δ fails dominate volume.

---

## 2. Transfer / persistence

### Overall held-out persistence

From `transfer.persistence_summary` / `eval/persistence_report.json`:

| gate | result |
|------|--------|
| Verdict | **supported** (`persistence_supported=true`, `fail_closed=false`) |
| Train success / major | 0.4570 / 0.2871 |
| Val success / major | 0.4299 / 0.2897 |
| Val major 95% CI | [0.2483, 0.3310] (LB > 0) |
| Disclosure | BLIP-rr / local slot-product only — **not** Equal-cat |

Val major_rate ≈ train major_rate (0.2897 vs 0.2871). Val success is slightly lower (−0.027 absolute) but well above the floor gate (0.15).

### Category where train gains do **not** fully transfer

| category | Δ succ (val−train) | Δ major (val−train) | reading |
|----------|-------------------:|--------------------:|---------|
| **color** | **−0.0501** | −0.0239 | Clearest transfer soft spot: lower val success than train |
| shape | +0.0823 | +0.0451 | Val **higher** than train on this snapshot (85 attempts — interpret with CI, not as “shape is solved”) |
| texture | −0.0089 | +0.0601 | Success nearly flat; majors **higher** on val (n=50 — still small vs train 718) |

**Honest caveats:** shape_val and texture_val attempt counts (85 / 50) are much smaller than color_val (300). Persistence remains **supported overall**, but **color is the category where train success does not fully carry** (−5.0 pp). Do not invent Equal-cat category scores from these rates.

---

## 3. Failure taxonomy (volume-ranked)

From `FAILURE_TAXONOMY.json` (`n_failure_rows`=1642 of 3003):

| class | count | train/val | note |
|-------|------:|-----------|------|
| `best_equals_identity` | **681** | 574 / 107 | BoN never beats k0 |
| `identity_ceiling_weak_delta` | **360** | 302 / 58 | Identity already ≥ slot_min, Δ < delta_min |
| `slot_gate_fail_despite_delta` | **334** | 290 / 44 | Product Δ ok but a slot < slot_min |
| `cannot_derive_slots` | **144** | 123 / 21 | Sentence / copular / spatial prompts |
| `slot_gate_fail` | **110** | 95 / 15 | Best fails per-slot threshold |
| `delta_below_min` | 7 | thin | |
| `runtime_error` | 6 | thin | BLIP server / KeyError |

Together, **identity-tied fails** (`best_equals_identity` + `identity_ceiling_weak_delta`) = **1041** — the dominant regime. Slot-gate classes (`slot_gate_fail_despite_delta` + `slot_gate_fail`) = **444** — ranking/scoring mismatch. Parser hard-errors = **144**.

---

## 4. Best vs worst: measured WHYs

### 4.1 Best cluster — separable two-slot NPs (color / clear materials)

Of top-15 successes by Δ (`BEST_WORST_CASES.json`):

- Hypothesis tags: `two_slot_color_separable`×10, `texture_material`×2, `shape_geometry_binding`×2, `sentence_slot_parse`×1.
- Read cross-check on those 15: **PASS×9, SOFT-PASS×2, FAIL-CLOSED×4**.

**Pattern A — binding separability (supported):** Classic `a ADJ NOUN and a ADJ NOUN` with **visually distinct, common objects** (shirt/tie, umbrella/raincoat, piano/stool, wooden door/glass bottle, chopsticks/leather shoes). Identity often near-zero product; BoN finds a frame with both bindings → Δ ≈ 0.93–0.96. Tier B often agrees (e.g. `color_train:437` PASS, `color_train:407` PASS, `texture_train:161` PASS after ledger-text correction, `texture_train:103` PASS).

**Pattern B — metric-only majors (fail-closed WHYs):** Same Δ band includes:

| prompt_id | Δ | Read | WHY |
|-----------|--:|------|-----|
| `color_train:98` | 0.957 | FAIL-CLOSED | Green bench ok; “red book” reads as wedge/log — **noun miss under high product** |
| `color_train:671` | 0.945 | FAIL-CLOSED | **Sentence** multi-object + field color; one motorcycle, wrong field |
| `shape_train:242` | 0.941 | FAIL-CLOSED | Size contrast without correct **small cat** noun |
| `shape_val:8` | 0.935 | FAIL-CLOSED | **Geometry glyph** ≠ pentagonal sign + pyramidal paperweight |

So high Tier-A Δ is **necessary but not sufficient** for promotion.

### 4.2 Worst cluster — identity ceiling + hard geometry / multi-material sentences

Top-15 worst fails are almost all `best_equals_identity` (14/15) with identity BLIP product ≈ **0.979–0.988** (one `identity_ceiling_weak_delta`: `color_train:338`). Tags: `texture_material`×6, `shape_geometry_binding`×4, `other_or_surreal_merge`×3, plus sentence/color-swap.

**Pattern C — identity already “wins” the scorer:** When k0 already scores ~0.98, N=8 resampling cannot improve Tier-A success. Examples: diamond cufflink / pyramidal tie clip; pyramidal + conical candle; wooden spoon + glass jar + metallic honey **sentence**; fluffy towel on glass shower door. These are **not** evidence that the image is compositionally perfect — only that BLIP product saturates on identity.

**Pattern D — shape geometry / rare compound nouns:** Worst and FAIL-CLOSED majors share **fine-grained shape adjectives** (pentagonal, pyramidal, teardrop, diamond cufflink) where SD-Turbo priors favor near-miss glyphs. Val majors `shape_val:8`, `shape_val:14` are Read FAIL-CLOSED despite high Δ.

**Pattern E — sentence vs NP prompts:** `cannot_derive_slots` examples are copular/spatial sentences (“A black cat is inside a white toilet.”, purse on bench). Worst list also includes sentence forms that **do** parse but still hit identity ceiling (`color_train:572`, `606`, `607`, `texture_train:694`). NP two-slot form is over-represented among Read PASS majors; sentence form is over-represented among parser errors and saturated fails.

**Pattern F — noun rarity / required-noun bird:** Campaign N=8 `color_val:136` / `:135` bird+bear → Read **FAIL-CLOSED** despite high Δ. Amplify **N=32** on `:136` → Read **PASS** (same audit file). Evidence that some hard nouns are **capacity-limited under N=8**, not permanently unsolvable — without claiming Equal-cat lift.

### 4.3 Texture materials (mixed)

- **Succeed when materials are visually crisp and NP-formed:** wooden/glass, wooden/leather (`texture_train:161`, `:103`; val `texture_val:10`, `:72`, `:7` Read PASS/SOFT).
- **Fail when identity saturates or material is subtle / multi-clause:** metallic+fluffy, plastic+fabric, wooden+fluffy rug, multi-material action sentences.
- Val texture major_rate (0.34) looks strong but n=50; Tier B already shows FAIL-CLOSED on rare small objects (`texture_val:31` eraser → knitted scrap).

### 4.4 Tier B audit summary (honest)

`read_audit_majors_2026-12-03.json`: **47** audits → PASS **21**, SOFT-PASS **12**, FAIL-CLOSED **14** (field `tier_b_pass_count`=33 = PASS+SOFT). At audit time Tier A metric successes ≈1173. **Do not equate ledger success rate with Read pass rate.**

---

## 5. Question / evidence map

| Question | Evidence status | Source |
|----------|-----------------|--------|
| Do BLIP-rr gains persist on held-out prompts? | **Supported** (gates G1–G6) | `persistence_report.json` |
| Does every category transfer equally? | **No** — color val success −5.0 pp vs train | cluster JSON transfer block |
| Are high-Δ majors visually valid? | **Mixed** — ~4/15 top-Δ FAIL-CLOSED | best/worst + Read |
| Are streams a new prompt set? | **No** — resample same CompBench lines | dataset pin + status `idea=A` |
| Is Equal-cat 0.6135 beaten? | **Not claimed / not measured here** | baseline honesty fields |

---

## 6. Top 3 WHY-patterns (executive)

1. **Separable two-slot NP color/material pairs** drive most high-Δ, Read-PASS majors — identity starts broken; BoN finds both objects with correct attributes.
2. **Identity-ceiling / best_equals_identity** (~1041 rows) dominates failures — especially high-identity texture/shape geometry and sentence scenes; N=8 cannot move the Tier-A label.
3. **Metric–Read gap on rare nouns & fine geometry** (bird, pentagonal/pyramidal, book-as-wedge, sentence multi-object) — Tier A majors can be FAIL-CLOSED; N↑ (measured N=32 bird) helps some noun misses; shape glyph cases need different protocol (e.g. Idea B overlay), not more of the same N=8 product ranking alone.

---

## 7. Unresolved assumptions (flagged)

- Val shape/texture rates may shift as attempt counts grow toward color_val scale.
- Shortlist=4 + CLIP prefilter may systematically drop rare-noun candidates before BLIP (hypothesis — see companion file).
- Slot parser coverage incompleteness inflates color error rate and may bias which sentence prompts ever enter BoN scoring.
- No sealed Equal-cat BLIP-VQA numbers in this OUT directory — any protocol tweak must be falsified on Tier A/B first, then Equal-cat only under the declared gate protocol.
