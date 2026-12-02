# Dec 5 add-on: multi-seed noun-min rerank (proposal)

**Status:** Design note for when GPU returns. Does **not** clear Equal-cat alone.

## Idea

For each Phase-A prompt (especially `REQUIRED_NOUN_IDS`), run the joint 50-pt ReNO trajectory from **K** different initial seeds (K=4–8), decode each `best` latent, then **pick argmax noun-min CLIP** over `ATTRIBUTE_SLOTS` phrases — not ImageReward.

Motivation: local BoN showed IR pick can prefer two-bear scenes while noun-min recovers a bird; gate nouns also improved under noun-min BoN (3/3).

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
  - `pick_argmax_noun_min`
  - `required_noun_multiseed_plan`
- Emit plan: `python src/gate_nounmin_multiseed_config.py --k 4`
  → `artifacts/gate_nounmin_multiseed_plan_2026-12-02.json`
- Tests: `tests/test_gate_nounmin_multiseed.py`

## Local evidence paths

- `artifacts/reports/enhancement_campaign_results_2026-12-02.md` (**clear feat** documented)
- `artifacts/reports/noun_min_bon_gate15_merged_2026-12-02/REPORT.md`
- `artifacts/reports/noun_min_bon_gate_nouns_2026-12-02/REPORT.md`
- Code: `src/noun_min_bon_select.py`
