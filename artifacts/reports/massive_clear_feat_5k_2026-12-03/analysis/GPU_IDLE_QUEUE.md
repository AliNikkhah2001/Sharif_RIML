# GPU-idle probe queue (ML knobs + Researcher H1–H5)

Pinned to Researcher H1–H5 (`RESEARCHER_HYPOTHESES_2026-12-03.md`) and ML plan `ML_CLUSTER_ACTION_PLAN_2026-12-03.md`.  
**Do not run GPU probes while** `massive_clear_feat_campaign.py` holds CUDA (Idea A, streams=6, flock `/tmp/riml_massive_clear_feat.lock`).

Measured wall (ledger non-error): mean ≈ **16.8 s/prompt** at N=8 → N=32 ≈ **~60–70 s/prompt**.

## Now (CPU — no CUDA steal)

| Pri | Hyp | Action |
|----:|-----|--------|
| 1 | H3 | Offline min-slot re-rank on existing `generated/*/k*.png`; compare Read vs product picks on FAIL-CLOSED majors |
| 2 | H4 | `derive_slots` expanded for remaining sentence fails; refresh via `scripts/refresh_clear_feat_cluster_analysis.sh` → `READ_QUEUE_RANKING.*` |
| 3 | — | Tier-B Read from `READ_QUEUE_RANKING.md` (pri=0 FAIL-CLOSED first) |

## When flock free OR second GPU (exact knobs)

### 1. H1 — N=32 amplify (bird-like / identity-tied) — KEEP FIRST

| Knob | Value |
|------|------:|
| idea | `A` |
| N | **32** (8→32) |
| shortlist | **8** (campaign uses 4; H2 arm) |
| streams | **1** |
| out | `../amplify_n32/READ_FAILCLOSED_WAVE/` |
| resume | separate out (new attempt keys `A|…|N32`); do not rewrite main N=8 ledger |

**prompt_ids (stock CompBench only):**
`color_val:135,color_val:136,color_val:174,color_val:19,color_val:12,color_val:51,shape_val:83,shape_val:8`

Optional pri=0 add-ons: `color_train:98,texture_val:31,shape_val:14` + ≥15 `best_equals_identity` hard ids if wall allows.

```bash
flock -n /tmp/riml_massive_clear_feat.lock \
  .venv/bin/python -u src/massive_clear_feat_campaign.py \
  --split all --streams 1 --n 32 --shortlist 8 --idea A \
  --prompt-ids "color_val:135,color_val:136,color_val:174,color_val:19,color_val:12,color_val:51,shape_val:83,shape_val:8" \
  --blip-device cpu --device cuda --target-successes 9999 \
  --out artifacts/reports/massive_clear_feat_5k_2026-12-03/amplify_n32/READ_FAILCLOSED_WAVE
```

- **Wall:** ~8 ids × ~67 s ≈ **9–12 min** exclusive GPU.
- **SUCCESS:** on ≥5 bird/mouse/cake/tin FAIL-CLOSED ids, N=32 Read PASS+SOFT **>** N=8; keep `color_val:136` PASS; flip `color_val:135`.
- **Kill:** N=32 Read PASS+SOFT ≤ N=8 on panel **and** Tier-A major_rate lift <0.10.

### 2. H2 — shortlist / BLIP-first (paired with #1)

Arms on the **same** prompt_ids as #1: shortlist=4 vs =8 (default idle =8). BLIP-all only if exclusive GPU >30 min. Endpoint = Read noun-presence on selected frame (≥12 matched ids when extended).

### 3. H5 — Idea B volcano overlay — KEEP SECOND

| Knob | Value |
|------|------:|
| idea | `B` |
| N | **32** |
| shortlist | **8** |
| streams | **1** |
| overlay | `configs/attribute_slots_overlay.json` |
| id | `shape_val:181` (ledger/GATE; CompBench 0-based `shape_val:180`) |
| score | original slots; aug **gen_text** only |
| out | `../ideaB_volcano_overlay/` |

Optional narrow shape companions (≤10 stock): `:8`, `:14`, `:79` — **no cricket**.

```bash
flock -n /tmp/riml_massive_clear_feat.lock \
  .venv/bin/python -u src/massive_clear_feat_campaign.py \
  --split val --streams 1 --n 32 --shortlist 8 --idea B \
  --prompt-ids "shape_val:181" \
  --overlay-json artifacts/reports/massive_clear_feat_5k_2026-12-03/configs/attribute_slots_overlay.json \
  --blip-device cpu --device cuda --target-successes 9999 \
  --out artifacts/reports/massive_clear_feat_5k_2026-12-03/ideaB_volcano_overlay
```

- **Wall:** ~1–2 min.
- **SUCCESS:** Δ>0 **and** Read distinct conical volcano + pyramidal mountain.
- **Kill:** metric↑ + wrong-object Read → kill overlay permanently.

### 4. Low-yield texture identity-tied (after #1–#3)

Ids: `texture_train:694,texture_train:139,texture_train:34,texture_train:312,texture_train:556,texture_val:207` — N=32/shortlist=8/Idea A. SUCCESS ≥2/6 Read PASS/SOFT.

### 5. Kaggle Lane-B ≥10h (quota ~2026-12-05)

Deep queue → `notebooks/kaggle_clear_feat_longrun` with hard-cluster bank + checkpoints; **not** a smoke. Equal-cat sealed eval only after noun Read — do not claim beat of **0.6135**.

## Equal-cat

Prep only until **2026-12-05**; see `../EQUAL_CAT_STAGING.md`. Not a success criterion for H1–H5.
