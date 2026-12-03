# GPU-idle probe queue

Pinned to [Researcher](466f8221-3799-4ea5-b64f-7145aa531a12) H1–H5 (`RESEARCHER_HYPOTHESES_2026-12-03.md`).  
**Do not run GPU probes while** `massive_clear_feat_campaign.py` holds CUDA (Idea A).

## Now (CPU — no CUDA steal)

| Pri | Hyp | Action |
|----:|-----|--------|
| 1 | **H3** | Offline min-slot re-rank on existing `generated/*/k*.png`; compare Read vs product picks on FAIL-CLOSED majors |
| 2 | **H4** | Expand `derive_slots` for the 144 `cannot_derive_slots` stock strings (color-heavy); re-queue errors only |

## When flock `/tmp/riml_massive_clear_feat.lock` free OR second GPU

### 1. H1 — N=32 amplify (bird-like / identity-tied)
- Ids: `color_val:135`, `color_val:136`, plus other bird/mouse/cake FAIL-CLOSED from `read_audit_majors_2026-12-03.json`; mix ≥15 hard ids with `best_equals_identity` / identity_prod≥0.95
- Out: `../amplify_n32/READ_FAILCLOSED_WAVE/`
- Kill: N=32 Read PASS+SOFT ≤ N=8 on panel **and** Tier-A major_rate lift <0.10

### 2. H2 — shortlist / BLIP-first (paired with H1)
- Arms: CLIP shortlist=4 vs =8 vs BLIP-all (compute-capped)
- Endpoint: Read noun-presence on selected frame (≥12 matched ids)

### 3. H5 — Idea B volcano / fine-geometry overlay
- Ids: `shape_val:180` (0-based; gate alias `shape_val:181`) + narrow ≤10 stock shape ids (`:8`, `:14`, `:79` if present); **no cricket**
- Overlay: `configs/attribute_slots_overlay.json` — aug gen text; score **original** slots
- Out: `../ideaB_volcano_overlay/`
- Kill: metric↑ + wrong-object Read

## Equal-cat
- Prep only until **2026-12-05**; see `../EQUAL_CAT_STAGING.md`. Not a success criterion for H1–H5.
