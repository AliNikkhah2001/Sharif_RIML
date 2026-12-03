# GOAL STATUS

Updated: `2026-12-03T21:54:14.215212+00:00`

- **Equal-cat > 0.6135:** NOT MET. stage-from-bank **180/180**. Post-5k decode uses Idea A + Idea B for hard ids (181/297/30). Official CUDA BLIP still required.
- **Train-quota Idea A:** **2155 / 5000** (streams=8; restarted after texture_30 Idea B pause).
- **Tier B:** n=168 PASS+SOFT=107; val {'n': 77, 'verdicts': {'PASS': 26, 'SOFT-PASS': 23, 'FAIL-CLOSED': 28}, 'pass_soft': 49}.
- **texture_val:30 Idea B:** Δ≈0.312 (vs A≈0.116) but FAIL-CLOSED / not Tier-A (jar clear, plastic container missing). Keep-narrow only.
- Noun-gate (clear-feat): bird PASS / tin SOFT / volcano SOFT. `not_equal_cat_blip`.
