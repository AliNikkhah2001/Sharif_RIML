# Evaluator report: supervised HyperNoise / MSE mapper path

**Date:** 2026-11-30  
**Primary data:** `artifacts/mapper_export_merged_v2_dedup` (n_train=1714, n_val=353)  
**Runner:** `artifacts/multiagent_diagnosis/run_evaluator_diagnostics.py` (~6.5 min CPU)  
**Artifacts:** `outputs/*.json`, `figures/A–E_*.png`, `evaluator_metrics.json`

## Executive verdicts

| Question | Verdict | Evidence |
|---|---|---|
| Is supervised MSE mapper path sufficient for promote gate (val MSE ≪ 0.03 **or** clear VQA win)? | **No** | Best gap ≈ 2.0e-4; identity floor ≈ 0.0416; M1/M2 VQA **below** random |
| Can more data/compute alone plausibly clear the gate? | **No** | Inv-n asymptote gap ≈ 2–3e-4; need gap ≈ 1.16e-2; 10× n still ~2e-4 |
| What next is empirically justified? | **Short TTO / reward-tilt HyperNoise** | TTO proxy hits MSE&lt;0.03 in 5 steps on real teacher targets; feedforward cannot |

---

## A) Residual magnitude / identity floor

Computed on dedup **validation** latents (not invented):

- **Identity floor** \(\mathbb{E}\|y-z\|^2\) = **0.041623** (p10=0.0327, p50=0.0416, p90=0.0510)
- Only **5.1%** of samples have identity MSE already &lt; 0.03 → gate is not a “typical” residual size
- Identity explains **R² = 0.960** of Var(y) (elementwise); teacher Δ is a thin shell on top of z
- \(\mathrm{rms}(\Delta)/\mathrm{rms}(z)\) ≈ **0.204**; power SNR \(\|\Delta\|^2/\|z\|^2\) ≈ **0.042**
- Shuffle-z MSE ≈ **2.03** (pairing destroyed) vs identity 0.042 → z carries almost all structure; Δ is small

**Implication:** Supervised targets sit on an identity floor ~0.0415. Hitting 0.03 requires removing ~28% of residual energy that is mostly **seed-specific** teacher update noise relative to a shared prompt map.

Figure: `figures/A_residual_magnitude_hist.png`

---

## B) Scale law / backoff

Historical measured gaps (identity − best):

| Run | n_train | gap |
|---|---:|---:|
| local_v1 | 1080 | 1.45e-4 |
| merged_v1 | 1352 | 1.99e-4 |
| merged_v2_dedup | 1714 | 2.02e-4 |
| merged_v2 | 2056 | 2.18e-4 |

CPU subsample retrain (6 epochs, width=48) on dedup export: gap rises smoothly from **3.1e-5 @ n=200** → **1.9e-4 @ n=1714**.

Fits:

- \( \mathrm{gap} \approx a + b/n \): **a ≈ 2.0e-4 (sub) / 3.0e-4 (hist)**  
- Asymptotic MSE ≈ **0.04133–0.04143** (still ≫ 0.03)
- Gap needed for MSE=0.03: **0.01162** (~40–60× larger than asymptote)
- Predicted gap at **10×** data (n≈17k): still **~1.9–2.9e-4**
- Power-law solve for gap=0.0116: **null** (fitted exponents do not point toward that regime)

**Verdict:** Scaling supervised MSE data/compute alone **cannot** clear the promote MSE gate under observed laws.

Figure: `figures/B_scale_law_gap_vs_n.png`

---

## C) Oracle / capacity

| Probe | MSE | Hits 0.03? |
|---|---:|---|
| Identity val | 0.041623 | no |
| **Memorize val→val** (20 ep ConvResidualHyperNoise) | **0.041066** | **no** |
| Train self-fit (n=400, 15 ep) | 0.040781 | no |
| Ridge PCA→Δ recon (proxy) | 0.041710 (worse) | no |

Prompt leakage: **72%** of val prompts appear in train (embedding hash). Dedup ckpt gap on overlap prompts **2.14e-4** vs held-out prompts **1.61e-4** (both tiny).

**Sibling-seed mean Δ (in-prompt):** MSE **0.0522** — *worse* than identity **0.0414**. Global mean Δ: 0.04139 (near identity).

**Interpretation (important):** Teacher updates are **not** a shared prompt-level offset reusable across seeds. “Single-prompt OK-ish” is consistent with memorizing particular \((z,y)\) pairs / optimizing that z; **cross-seed and cross-prompt transfer of Δ fails**. Even with same-set memorization, this architecture cannot approach 0.03 — the supervised target + model class is capacity-limited relative to the gate, not merely data-limited.

Figure: `figures/C_oracle_capacity.png`

---

## D) Noise-to-signal (dedup best.pt)

- Pred MSE = **0.041421** (matches summary); gap = **2.02e-4**
- Predicted Δ energy / true Δ energy = **0.72%** (near-identity residual head)
- Mean cos(pred Δ, true Δ) = **0.071**; global element corr = **0.071**
- Per-prompt R² vs identity: mean **0.0052**, 77% prompts weakly positive, max ~0.027

Signal alignment is real but **tiny** — statistically above zero, far below distinguishable / promote thresholds.

Figure: `figures/D_noise_to_signal.png`

---

## E) Distinguishable-gain criteria (numeric)

### Latent MSE

- Bootstrap SE of mean identity MSE (val n=353): **4.25e-4**
- **Distinguishable gap min** = max(3·SE, 2·epoch-std, 0.001) = **0.00127**  
  → absolute MSE ≲ **0.04035** to count as distinguishable vs identity
- Promote gap need: **0.01162**
- All measured HyperNoise gaps (**1.5–2.2e-4**) are **not distinguishable** under this bar

### VQA (from `kaggle_vqa_v9_primary/vqa_summary.json`)

Equal-weight overall means:

| Method | VQA |
|---|---:|
| random | 0.6135 |
| teacher | 0.7427 |
| m1 | 0.5890 |
| m2 | 0.5881 |

- Headroom teacher−random = **+0.129**
- **Practical distinguishable:** +**0.02** absolute vs random  
- **Strong / clear win:** ≥ halfway to teacher → +**0.065**  
- Conservative 3·SE proxy (~0.109) is harsh for continuous BLIP scores; prefer practical/strong above for gates
- M1/M2 are **−0.025** vs random → fail every VQA bar

Figure: `figures/E_distinguishable_thresholds.png`

---

## F) Positive control: TTO proxy on real teacher targets

On 64 val pairs, Adam steps minimizing \(\|z-y\|^2\):

| Steps | MSE | &lt;0.03? |
|---:|---:|---|
| 0 (identity) | 0.0414 | no |
| 5 | **0.0072** | **yes** |
| 10 | 0.0036 | yes |
| 40 | 0.00019 | yes |

**Proxy caveat:** target is teacher latent, not live reward/VQA. Shows the **optimization** problem is solvable when the objective sees the right signal; **feedforward amortization of Δ** is not.

Output: `outputs/F_tto_proxy_on_teacher.json`

---

## Ranked next experiments (with pass/fail)

1. **Short TTO with real reward (GPU)** — Highest priority.  
   - Pass: VQA ≥ random+0.02 (practical) or +0.065 (strong); optional teacher-latent proxy MSE ≪0.03 after TTO.  
   - Fail: no VQA lift within step budget.  
   - Expected delta: MSE proxy already −0.03 absolute in 5 steps; VQA +0.02..+0.06 if reward tracks teacher.

2. **HyperNoise-as-optimizer / reward-tilt** (train residual to ascend reward, not MSE-to-y).  
   - Pass: reward/VQA beats identity/random by practical delta; residual energy not collapsed to ~0.7% of teacher Δ.  
   - Fail: identity collapse or VQA regression (M1/M2 pattern).

3. **Amortize optimizer state / single-prompt TTO meta-learning** (not Δy−z).  
   - Pass: held-out prompts get distinguishable MSE gap ≥0.00127 **and** VQA practical win.  
   - Fail: train-prompt-only memorization.

4. **Backoff: stop scaling supervised MSE corpora** (negative control).  
   - Pass: 2× more pairs changes gap by ≪1e-4 (confirms plateau).  
   - Only reopen if gap unexpectedly ≫0.001.

---

## Threats to validity / residual uncertainty

- Val/train prompt overlap is high (72%); reported “generalization” gaps are soft. Held-out-prompt slice still shows near-zero gap.
- Subsample scale-law used shorter/narrower training than production runs; direction agrees with historical points.
- Ridge/PCA oracle is a compressed proxy, not a universal capacity upper bound — but **same-set neural memorization** already fails the 0.03 gate.
- TTO positive control uses teacher y, not BLIP-VQA reward; GPU reward TTO remains unproven here.
- VQA SE used for conservative bar assumes rough independence; prefer predeclared +0.02 / halfway rules.

---

## Bottom line

The supervised ReNO-Δ amortization path is **falsified for the promote gate**: identity floor ~0.0416, explained residual R²~0.5% per prompt, asymptotic data-scaling gap ~2e-4 vs required ~1.2e-2, and audited VQA below random. **More pairs alone will not fix this.** Next work should target **test-time / reward-tilted optimization**, with the pass/fail bars above.
