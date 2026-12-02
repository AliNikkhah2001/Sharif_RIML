# What may help now — hypotheses & measurement plan

**Goal (unchanged):** Equal-cat Disentangled BLIP-VQA **> 0.6135** + Read-validated samples.  
**Blocked:** Kaggle GPU until **2026-12-05**. Local MPS free (v3 12/12 done).

## What may help (priority)

| ID | Idea | Why | Risk |
|----|------|-----|------|
| H1 | **Best-of-N sampling** (N seeds, pick by CLIP / ImageReward) | Cheap; tests if selection beats single draw without learning Δ | IR/CLIP may reward aesthetics over binding (same failure as IR-TTO) |
| H2 | **Joint multi-reward pick** among N candidates (HPS+IR+CLIP+Pick if loadable) | Aligns with teacher objective | Heavy; may still miss nouns |
| H3 | **Teacher z\* oracle** decode | Upper bound: proves enhancement is possible in latent space | Not a deployable method |
| H4 | **Prompt-kNN residual transfer** (retrieve train z\*,z0 by embedding; apply Δ) | Tests whether similar prompts share usable Δ | Prior stats say within-prompt Δ are orthogonal across seeds |
| H5 | **Same-prompt multi-seed mixture** (average / pick among teacher Δs) | Explicit multi-modality | Mean-Δ already failed; pick needs a score |
| H6 | **Short joint ReNO TTO** (few steps, not IR-only) | Prior: IR↑ binding fails; joint teacher binds better | Slow on MPS; GPU gate is the real version Dec 5 |
| H7 | **Stop promoting latent-MSE mappers** | Train↑ val≈id is settled | Negative result already |

## Measurements (every method)

1. **Latent MSE** vs teacher z\* (when teacher pair exists) — secondary only.
2. **ImageReward** (and CLIP if available) on decoded images.
3. **Noun/binding Read** on fixed prompts: bird+bear, square tin, volcano, elephant+mouse, stoplights, leaf+butterfly.
4. **Win rate vs identity** on Read (clear visual binding improvement).
5. **Fail closed:** no Equal-cat claim without official BLIP.

## Success for this campaign

**Clear feat** = on ≥2 held-out-style prompts, a method’s decoded image is **visually better-bound** than identity **and** metric (IR or CLIP) does not rely on cheating alone — ideally teacher-oracle shows the ceiling; Best-of-N or joint pick shows a *method* win.

## Experiment order

1. H3 oracle grids (ceiling).
2. H1 Best-of-N CLIP + IR on 4–6 prompts.
3. H4 kNN residual (expect weak — documents failure).
4. If H1 wins on Read → scale N and add H2 weights; report.
5. If H1 fails binding like IR-TTO → pivot H6 short joint TTO on 2–3 noun prompts.
6. Write full report under `artifacts/reports/enhancement_campaign_2026-12-02/`.
