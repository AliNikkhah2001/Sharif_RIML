# Agent collab notes — Researcher → ML Engineer

**Campaign:** Idea A live — **do not** interrupt `massive_clear_feat_campaign.py` / BLIP server / watchdog.  
**Researcher deliverables (this turn):** `RESEARCH_SYNTHESIS_BEST_WORST.md`, `NEXT_IDEAS_RANKED.md`, this file.  
**ML Engineer analyses requested below were absent** at write time (`BEST_WORST_CASES.md`, `PROMPT_CLUSTER_PERFORMANCE.md` not found). Please produce them from `ledger.jsonl` without stopping GPU.

---

## Tier language (shared contract)

| Label | Allowed claim | Forbidden claim |
|-------|---------------|-----------------|
| Tier A | “BLIP-rr Δ / success / major rates …” | “beats random 0.6135” |
| Tier B | “Read PASS/SOFT/FAIL on inspected ids …” | “Equal-cat improved” |
| Sealed | Only after official Equal-cat run | Inferring from Tier A/B |

Every plot/table header must include `not_equal_cat_blip: true` when sourced from this campaign.

---

## Priority asks (ordered)

### P0 — Fix / reconcile Read audit integrity

1. **`texture_train:161` mismatch**  
   - Ledger: text = `a wooden door and a glass bottle`, Δ≈0.958, paths under `generated/texture_train_161_s0_A/`.  
   - Audit row: text = `a rubber band and a metallic desk lamp`, FAIL-CLOSED, while `read_note` describes door+bottle.  
   - **Need:** corrected audit object + note whether Tier B should be PASS/SOFT for door/bottle; never leave contradictory text in the JSON.

2. **Join key table** for all 28 audits:  
   `prompt_id | audit.text | ledger.text | identity_path exists | best_path exists | verdict`  
   Fail closed any row with text mismatch.

### P1 — Tables Researcher will cite next

| ID | Table | Spec | Why |
|----|-------|------|-----|
| T1 | `BEST_WORST_CASES.md` | Top-25 / bottom-25 by Δ among **successes**, with `split, category, text, delta, min_blip_slot, identity_product, slots_source, success_image_path` | Anchors B1/W1 patterns |
| T2 | `PROMPT_CLUSTER_PERFORMANCE.md` | Cluster by: template vs sentence; color/shape/texture; “rare second noun” (bird, mouse, cricket, tin, volcano); shape-adj (pentagonal/pyramidal/conical) — columns: attempts, success_rate, major_rate, mean Δ | Tests H2–H4 |
| T3 | Slot-floor near-misses | All fails with Δ≥0.05 and `min(blip_slots)<slot_min` — count by category; histogram of min_slot | Separates W4 from W1 |
| T4 | Val coverage matrix | attempts/success/majors for each `*_val` file line-budget vs attempted ids; **highlight texture_val** | Drives front-load idea |
| T5 | Tier A vs Tier B contingency | For audited ids only: Δ bin × Read verdict counts | Quantifies proxy gap |
| T6 | ATTRIBUTE_SLOTS vs derived | The 14 overlay rows vs derived matched on category — success/major rates | Overlay policy |

### P2 — Plots (save under `analysis/figures/`)

| ID | Plot | Notes |
|----|------|-------|
| F1 | Train vs val success_rate & major_rate by category (bar) | Annotate texture_val n=5 |
| F2 | Δ histogram train vs val | Mark 0.05 / 0.20 thresholds |
| F3 | Identity `blip_product` vs Δ scatter (successes) | Color by Read verdict if audited |
| F4 | Rolling train success rate (window 200 attempts) | Campaign health vs kill <30% |
| F5 | Sentence vs template success rate | Support parser work |

Prefer PNG + a one-row `figures/MANIFEST.md` with script command used (reproducible).

### P3 — Targeted qualitative panels (paths only; no GPU steal)

Build **side-by-side identity | pick** contact sheets (can reuse existing PNGs):

1. **Best Tier B PASS:** `color_val:124`, `color_val:50`, `texture_val:72`, `color_train:437`, `color_train:407`.  
2. **Worst Tier B FAIL (metric lies):** `color_val:136` N=8, `color_val:135`, `color_val:51` (swap), `shape_val:8`, `shape_val:14`, `color_val:19`.  
3. **Capacity contrast:** `color_val:136` N=8 FAIL vs N=32 PASS (`amplify_n32/.../k31.png`).  
4. **Gate nouns status strip:** bird / square tin (`shape_val:83` — **needs first Tier-B Read this wave**) / volcano (`shape_val:181` Δ=0, no success image).

### P4 — Parallel experiment stubs (run only when CUDA free)

Document in `PROMPT_CLUSTER_PERFORMANCE.md` or a short `PARALLEL_QUEUE.md`:

- Texture_val id list not yet attempted (from `examples/dataset/texture_val.txt` minus ledger).  
- Bird-like FAIL-CLOSED amplify queue (from audit).  
- Idea B single-id volcano command (script pointer only; do not launch while A holds GPU).

---

## What Researcher does **not** need yet

- New Equal-cat numbers (blocked / sealed).  
- Revival metrics for MSE/M2/IR-TTO.  
- Full 5k qualitative gallery before Tier-B sampling plan exists.

---

## Data quirks already observed (verify, don’t re-discover blindly)

- Live process: streams=6, N=8, shortlist=4, idea A (`pgrep` confirmed).  
- Persistence `supported` with val attempts ≥390 but **texture_val attempts = 5**.  
- No negative Δ in ledger at snapshot (selection always ≥ identity product by construction of “best”).  
- 143 early errors (BLIP server / KeyError) — exclude from rate denominators or mark `error` clearly in T2.  
- `slots_source` almost all `derived`; only 14 `ATTRIBUTE_SLOTS`.

---

## Handshake checklist

When ML Engineer drops T1–T2 + P0 fix, Researcher will:

1. Update synthesis with cluster-level effect sizes (not cherry ids only).  
2. Re-rank Idea B/C/D kill thresholds with empirical rates.  
3. Draft Equal-cat **readiness** note (still no fake score): which Tier-B PASS ids are eligible image donors vs must regenerate under official seed grid.
