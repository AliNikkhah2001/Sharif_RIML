# Dec 5 add-on: multi-seed noun-min rerank (proposal)

**Status:** Design note for when GPU returns. Does **not** clear Equal-cat alone.

## Idea

For each Phase-A prompt (especially `REQUIRED_NOUN_IDS`), run the joint 50-pt ReNO trajectory from **K** different initial seeds (K=4–8), decode each `best` latent, then pick among finals by:

1. **argmax noun-min CLIP** over `ATTRIBUTE_SLOTS` (cheap), and/or
2. **argmax Disentangled BLIP slot-product** after a CLIP shortlist (stronger local probe; see merged BLIP-rr mean Δ **+0.523** on 4 prompts, bird/bear **+0.868**).

Not ImageReward. Motivation: IR pick can prefer two-bear scenes; noun-min / BLIP-rr recover missing nouns. Always **human Read** (cricket showed metric↑ without a readable cricket).

## Budget sketch (T4)

- Current gate: 15 prompts × 1 seed × ~0.3 GPU-h ≈ **~0.3–0.5 h** (existing estimate).
- With K=4 on **only** the 3 required nouns: +9 trajectories ≈ **+0.2–0.3 h**.
- Full 15×K=4 is likely **too expensive** before Equal-cat 180; prefer required-only rerank.

## Acceptance

- Still require **human Read** on bird / square tin / volcano.
- Noun-min pick is a **candidate chooser** among joint-ReNO finals, not a substitute for joint selection within a trajectory.
- Equal-cat BLIP still only after noun Read pass.

## Implementation (landed 2026-12-02)

- Helpers in `notebooks/kaggle_short_reno_gate/short_reno_gate_entry.py`:
  - `noun_min_multiseed_noise_seeds`
  - `pick_argmax_noun_min` / `pick_argmax_blip_slot_product`
  - `required_noun_multiseed_plan`
  - `extra_required_multiseed_jobs` + env **`RIML_GATE_MULTISEED_K`** (default 1)
- **Kernel wiring:** when `RIML_GATE_MULTISEED_K>1`, after the baseline 15 trajectories the CUDA path runs (K−1) extra joint seeds for `REQUIRED_NOUN_IDS` and writes `multiseed_candidates.json` + `ms_*` PNGs/latents for post-download noun-min/BLIP pick.
- Emit plan: `python src/gate_nounmin_multiseed_config.py --k 4`
  → `artifacts/gate_nounmin_multiseed_plan_2026-12-02.json`
- Tests: `tests/test_gate_nounmin_multiseed.py` (7 passed)

## Local evidence paths

- `artifacts/reports/enhancement_campaign_results_2026-12-02.md` (**clear feat** documented)
- `artifacts/reports/blip_rerank_merged_2026-12-02/REPORT.md` (core4 mean Δ **+0.523**)
- `artifacts/reports/noun_min_bon_gate15_merged_2026-12-02/REPORT.md`
- `artifacts/reports/noun_min_bon_gate_nouns_2026-12-02/REPORT.md`
- Code: `src/noun_min_bon_select.py`, `src/blip_rerank_bon_candidates.py`
- Gate helpers: `pick_argmax_noun_min`, `pick_argmax_blip_slot_product` in `short_reno_gate_entry.py`
- Plans: `artifacts/gate_nounmin_multiseed_plan_2026-12-02.json`, `artifacts/gate_blip_slot_multiseed_plan_2026-12-02.json` (~0.24 GPU-h K=4×3)
