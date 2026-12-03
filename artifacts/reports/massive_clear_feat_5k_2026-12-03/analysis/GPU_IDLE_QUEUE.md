# GPU-idle probe queue (Researcher ranks 2–3)

**Do not run while** `massive_clear_feat_campaign.py` holds CUDA (streams=6 Idea A).

When flock `/tmp/riml_massive_clear_feat.lock` is free OR second GPU available:

## 1. N=32 amplify — Read FAIL-CLOSED bird-like
- Ids: `color_val:135`, `color_val:136`, plus other bird/mouse/cake FAIL-CLOSED from `read_audit_majors_2026-12-03.json`
- Out: `../amplify_n32/READ_FAILCLOSED_WAVE/`
- Kill: N=32 Read PASS+SOFT ≤ N=8 on ≥5 ids

## 2. Idea B — volcano overlay only
- Id: `shape_val:180` (0-based; gate alias `shape_val:181`) only (no cricket)
- Overlay: `configs/attribute_slots_overlay.json`
- Aug gen text; score **original** slots
- Out: `../ideaB_volcano_overlay/`
- Kill: metric↑ + wrong-object Read

## Equal-cat
- Prep only until **2026-12-05**; see `../EQUAL_CAT_STAGING.md`


## 3. CPU / policy (ML Engineer) — no extra GPU
- Expand `derive_slots` for remaining sentence fails (`cannot_derive_slots`)
- Consider **min-slot** reject when only one slot carries Δ
- **Identity-ceiling**: if identity already passes slot_min and best≈identity, skip/label ceiling (reduces empty BoN churn)
- Always Tier-B Read before Equal-cat promotion
