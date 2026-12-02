# Researcher brief: ReNO / noise-mapper identity collapse

**Date:** 2026-11-30  
**Role:** Researcher (diagnosis only; no new training runs)  
**Workspace:** `/Users/alinikkhah/Documents/02 Research/Labs/RIML Sharif/Intro`  
**Companion JSON:** `artifacts/multiagent_diagnosis/researcher_findings.json`

## 1. Question / hypothesis map

| Layer | Statement | Status |
|---|---|---|
| Study question | Can supervised maps \(f(z,e(p))\to\hat y\approx z^\*\) amortize ReNO on frozen SD-Turbo without losing CompBench binding? | Open; current answer empirically negative on promote gates |
| Operating hypothesis (falsified for current family) | Feedforward MLP/FiLM/HyperNoise-residual MSE to stored ReNO latents will beat identity by a large margin (val MSE \(\ll 0.03\)) and/or win VQA vs random | **Falsified on measured artifacts** for ~1k–2k pairs |
| Competing hypothesis A | Collapse is **cross-prompt transfer**: architecture can fit one prompt’s seeds but not generalize \(\Delta\) across texts | Strong measured support |
| Competing hypothesis B | Collapse is **objective mismatch**: MSE to a trajectory point \(z^\*\) is the wrong amortization target vs reward-tilted \(p_0^\star\) | Strong literature + local negative scaling support |
| Competing hypothesis C | Collapse is **capacity / text interface**: tiny FiLM CNN ≠ UNet-LoRA text pathways | Literature-supported confound; not isolated yet |
| Promote gates (project) | val MSE \(\ll 0.03\) **or** held-out VQA win vs random toward teacher | Unmet (`promote_gate: false`) |

## 2. Measured evidence (project artifacts only)

Numbers below are quoted from frozen artifacts. They are not literature numbers.

### 2.1 Supervised mapper / HyperNoise residual (val latent MSE)

| Run | Artifact | train/val \(n\) | Identity val MSE | Best val MSE | Gate `<0.03` |
|---|---|---:|---:|---:|---|
| Prior MLP (imp-m1-w128-d2) | `artifacts/IMPROVEMENT_LOG.md` | 1080/180 (export) | 0.041521 | **0.041412** | no |
| ConvResidualHyperNoise local | `artifacts/hypernoise_local_v1/summary.json` | 1080/180 | 0.04152099 | **0.04137551** | no |
| HyperNoise expscalev2 shard2 | `artifacts/hypernoise_expscalev2_shard2_v1/summary.json` | 292/70 | 0.04232882 | **0.04215854** | no |
| Merged v1 | `artifacts/hypernoise_merged_v1/summary.json` | 1352/270 | 0.04147818 | **0.04127943** | no |
| Merged v2 (pre-dedup) | `artifacts/hypernoise_merged_v2/summary.json` | 2056/445 | 0.04165222 | **0.04143427** | no |
| Merged v2 dedup | `artifacts/hypernoise_merged_v2_dedup/summary.json` | 1714/353 | 0.04162291 | **0.04142100** | no |

Relative gains vs identity stay **&lt;0.5%**. Adding pairs from ~1.1k → ~1.7–2.1k **does not** approach 0.03; deduped merge **fails** to beat prior merged best (`beats_prior_merged: false`).

Export manifests: `mapper_export_merged_v1` (1622 total), `mapper_export_merged_v2` (2501, overlaps), `mapper_export_merged_v2_dedup` (2067 unique; 445 new from expscale-1 recovery). Recovery note: `artifacts/teacher_403_recovery_note.json` (`hypernoise_best_val_mse: 0.04142099`, `promote_gate: false`, `expscale0_status: "RUNNING"`).

### 2.2 Held-out alignment (vqav9) and latent diagnostics

From `reports/results/auto/heldout_vqa_overall.tex` / `artifacts/kaggle_vqa_v9_primary/vqa_summary.json` and `reports/results/auto/heldout_latent_mse_cosine.tex`:

| Method | Equal-cat VQA | Held-out latent MSE vs \(z^\*\) | Correction cosine |
|---|---:|---:|---:|
| random | **0.6135** | 0.0407729 | undefined (180) |
| teacher | **0.7427** | 0 | 1 |
| M1 | **0.5890** | 0.0407083 | 0.0490073 |
| M2 | **0.5881** | 0.0406744 | 0.0536625 |

M1/M2 are **at or below** random on VQA despite tiny MSE edges. Cosines ≈0.05 ⇒ predicted \(\widehat\Delta\) is nearly orthogonal to teacher \(\Delta\).

### 2.3 Controlled collapse probes (`artifacts/IMPROVEMENT_LOG.md`)

| Probe | Measured outcome |
|---|---|
| Single-example overfit | map MSE → 0 (capacity exists) |
| Linear / 1NN / mean-Δ | **worse** than identity on val |
| Full-set training | `net_abs` collapses ~0 by step 50; loss≈1.0 (mean prediction) |
| Zero-init + cosine (8 ep) | val MSE ≡ identity (rel ~3e-5) |
| Within-prompt seed split (10/2 seeds, same 90 prompts) | best rel improve **0.06%**; train never fits |
| **Single-prompt** 12-seed memorize | MSE **0.043 → 0.011** |
| Per-category 30-prompt slices | val improve ≤**0.1%** |
| NN prompt-specific adapters | val MSE **0.054** vs identity 0.0415 (**worse**) |

**Interpretation (measured):** feedforward \((z,\text{text})\to\Delta\) can memorize one prompt’s seed manifold but **does not transfer** across prompts on the 90-prompt (and later merged) exports.

### 2.4 Infrastructure / scale context (not scientific success)

- Secondary GPU exhausted until ~2026-12-05; primary expscale-0 still RUNNING (`teacher_403_recovery_note.json`).
- Short-TTO smoke (synthetic MSE proxy only): `artifacts/short_tto_smoke_v1.json` recovers ~99.5% of planted residual — **harness only**, not SD/reward.
- Pivot note: `artifacts/research_method_pivot_hypernoise_v1.md` already recommends reward-tilt / short-TTO over more supervised MSE.

### 2.5 What this project’s “HyperNoise” code actually is

`src/hypernoise_residual.py` + `src/train_hypernoise_local.py` implement **supervised** \(z+\Delta\) with MSE to stored \(y=z^\*\) (plus tiny \(\|\Delta\|^2\)). That is **not** the HyperNoise paper objective \(\tfrac12\|f\|^2 - r(g(z+f))\). Naming similarity must not be treated as method equivalence (`research/notes/lit_depth_hypernoise_amortization.md`).

## 3. Literature / theory (external; author-reported)

| Work | Citation | Claim relevant here | Relation to our failure |
|---|---|---|---|
| ReNO | Eyring et al., arXiv:2406.04312; https://github.com/ExplainableML/ReNO | Reward-gradient ascent on initial noise of one-step T2I (ImageReward/HPS/PickScore/CLIP mix); &lt;50 iters | Our **teacher**. Per-sample compute is what we try to amortize |
| Noise Hypernetworks | Eyring et al., arXiv:2508.09968; https://github.com/ExplainableML/HyperNoise | Online residual (often LoRA on generator) trained with **reward tilt**, ~70k prompts, no stored \(z^\*\) | Author GenEval: SD-Turbo 0.49 → HyperNoise 0.57 vs ReNO 0.63. **Different loss** than our MSE pairs |
| Golden Noise / NPNet | Zhou et al., arXiv:2411.09502; https://github.com/xie-lab-ml/Golden-Noise-for-Diffusion-Models | Supervised MSE on **100k** inversion+preference noise pairs; SVD+residual NPNet | Closest supervised pair trainer; teacher ≠ ReNO; scale ≫ ours |
| NoiseRefine | Ahn et al., arXiv:2412.03895 | Image-space distillation of guidance via LoRA residual; noise-space fit limited by inversion error | Suggests **pixel/reward** targets may beat pure noise MSE |
| LeNO | Kim et al., arXiv:2611.06255 | Amortize noise opt via Local GRPO on scalar rewards; residual transport + norm projection | Scalar-reward amortization without storing \(z^\*\) |
| ZeNO | Kim et al., arXiv:2605.11347 | Gradient-free path-integral TTO | Expensive teacher/search; motivation for amortization |
| InitNO | Guo et al., arXiv:2404.04650; https://github.com/xiefan-guo/initno | Attention-validity scores + noise opt for composition | Alternative TTO signal (not preference rewards) |
| Amortized optimization tutorial | Amos, arXiv:2202.00665 | Regression amortization works when solutions unique/tractable; **fails** when multimodal or when objective access matters | Predicts MSE-to-\(z^\*\) can collapse when \(z^\*\) is one of many high-reward noises |
| Residual identity / SGD | e.g. arXiv:2610.00615 | Residual nets with identity paths favor near-zero weights under many regimes | Compatible with measured near-identity residuals under MSE |

**Theory vs measurement:** Literature says reward-tilt or huge curated pair sets can work. Our **measurements** say small-FiLM MSE on ReNO pairs does not. No local run yet of true HyperNoise LoRA or LeNO.

## 4. Failure-mode hypotheses (ranked)

Prior odds are researcher judgment for *this* setup (sum≈1). They are not posterior probabilities from a formal model.

1. **Cross-prompt non-identifiability of \(\Delta\) under pooled embeddings** — prior **0.32**  
   *Measured:* single-prompt memorize succeeds; cross-prompt / category / within-prompt-seed transfers fail; cosine≈0.05.  
   *Falsify if:* token-level routing or UNet text pathways achieve large held-out cosine **and** VQA with same pair count.

2. **Wrong amortization objective (MSE to \(z^\*\) vs reward-tilted \(p_0\))** — prior **0.28**  
   *Theory:* HyperNoise Eq. (noise loss); Amos regression vs objective-based learning.  
   *Measured proxy:* more pairs + residual HyperNoise still stuck at ~0.041.  
   *Falsify if:* same backbone trained with differentiable reward recovers most of teacher VQA gap at matched latency.

3. **Architecture / text-conditioning confound (tiny FiLM ≠ generator LoRA)** — prior **0.15**  
   *Theory:* HyperNoise appendix (text pathways hard without reuse).  
   *Falsify if:* UNet-LoRA trained with **identical** MSE-to-\(z^\*\) still collapses ⇒ objective, not capacity.

4. **MSE–utility mismatch (latent MSE is a bad surrogate)** — prior **0.12**  
   *Measured:* VQA M1/M2 &lt; random while MSE slightly below identity; teacher VQA wins with MSE=0 by definition.  
   *Falsify if:* methods with **worse** MSE than identity still beat random VQA consistently.

5. **Absolute MSE gate unrealistic for this residual scale** — prior **0.08**  
   Identity ‖\(z-z^\*\)‖² ≈0.0415; gate 0.03 needs ~28% residual explained. Teacher corrections may be sparse/high-dim with small average energy.  
   *Falsify if:* any amortized method reaches MSE≪0.03 on this teacher **or** project replaces gate with VQA-only.

6. **Insufficient unique prompts alone (scale without objective change)** — prior **0.05**  
   *Against:* 1080→~2k pairs no material change. Literature successes are 70k–100k **and/or** different losses.  
   *Falsify if:* scaling to ≥10k **unique** ReNO prompts with same MSE/FiLM clears 0.03.

## 5. Will more data alone clear MSE ≪ 0.03?

**Verdict: no** (leaning; uncertainty remains on extreme scale + architecture change together).

**Claim.** Collecting more ReNO \((z,e,z^\*)\) pairs and retraining the same supervised MLP/FiLM/ConvResidualHyperNoise family is **unlikely** to drive val MSE from ~0.041 to ≪0.03.

**Evidence for “no”:**
1. Measured scale-up: best merged val MSE **0.041279** (1622-pair export) vs deduped **0.041421** (2067) vs identity ~0.0415 — flat near identity (`hypernoise_merged_*`).
2. Cross-prompt probes show transfer failure independent of mild capacity/epoch sweeps (`IMPROVEMENT_LOG.md`).
3. Golden Noise / HyperNoise author setups use **orders of magnitude** more prompts and/or **non-MSE** objectives — not a small increment past 2k.
4. Synthetic OpenRouter **text** inventory cannot create compatible teacher latents (`artifacts/synthetic_generation_decision_v1.json`).

**What could still change the verdict:** ≥10k unique ReNO prompts **plus** UNet-scale conditioner, or switching loss to reward tilt. That is **not** “more data alone.”

## 6. Alternative methods (distinguishable moves)

“Distinguishable” here means: (a) val MSE relative improve ≥5% vs identity **or** MSE &lt;0.03, **or** (b) equal-cat VQA above random 0.6135 by a predeclared margin toward teacher 0.7427 (e.g. ≥+0.03 absolute), with matched seeds.

| # | Name | Mechanism | Why it could move metrics | Code / papers | Proposed experiment | Expected distinguishable signal |
|---|---|---|---|---|---|---|
| 1 | True HyperNoise reward-tilt | LoRA residual \(z+f_\phi(z,c)\); loss \(\tfrac12\|f\|^2-r(g(z+f))\); no \(z^\*\) | Matches published amortization; bypasses MSE surrogate | arXiv:2508.09968; https://github.com/ExplainableML/HyperNoise | Port SD-Turbo HyperNoise on CompBench train prompts; eval sealed VQA | VQA toward teacher (author GenEval recovered most ReNO gain); MSE to our \(z^\*\) may stay mediocre |
| 2 | Short ReNO TTO | 5–20 reward-ascent steps on \(z\) at inference | Teacher already wins VQA; shorter budget may retain partial gain | arXiv:2406.04312; https://github.com/ExplainableML/ReNO; local `src/short_tto_runner.py` (smoke only) | GPU short-TTO ladder {5,10,20} vs 50-step teacher & identity | VQA monotonic in steps; latency–quality Pareto; may not touch MSE≪0.03 |
| 3 | LeNO / Local GRPO | Learn residual transport from **scalar** rewards; one correction at inference | Amortizes black-box rewards; avoids storing \(z^\*\) | arXiv:2611.06255 | Reproduce Local GRPO on SD-Turbo with ImageReward or CompBench-facing proxy | Reward↑ and/or VQA↑ at 1 forward; diversity diagnostics |
| 4 | Supervised UNet-LoRA on pairs (architecture ablation) | Same MSE-to-\(z^\*\) but HyperNoise-sized text pathways | Isolates architecture confound from objective | HyperNoise repo adapters + our safetensors | Matched updates vs ConvResidualHyperNoise on merged_v2_dedup | If still ~0.041 → objective/data; if MSE≪0.03 → architecture was bottleneck |
| 5 | Golden-Noise-scale / NPNet-style | Large curated noise pairs + SVD residual | Author success at 100k supervised pairs | arXiv:2411.09502; https://github.com/xie-lab-ml/Golden-Noise-for-Diffusion-Models | Either (i) NPNet on ReNO pairs or (ii) build 50k+ ReNO pairs | Distinguishable only if unique prompts ≫2k; else expect another identity plateau |
| 6 | Image/reward distillation (NoiseRefine-like) | Train mapper via \(r(G(\hat z))\) or feature \(\|\phi(G(\hat z))-\phi(G(z^\*))\|\) | Directly targets utility that VQA/rewards see | arXiv:2412.03895; perceptual loss literature | λ-sweep feature/reward loss on frozen G; memory gate first | VQA↑ even if latent MSE worsens (tests H4) |

## 7. Suggested falsification tests (for Evaluator)

1. **Scale-without-objective:** After expscale-0 lands, merge → retrain **identical** ConvResidualHyperNoise. Fail “more data alone” if best val MSE ≥ 0.039 (still far from 0.03) and relative gain &lt;2%.
2. **Objective swap:** Same LoRA backbone, MSE-to-\(z^\*\) vs HyperNoise reward loss, matched wall time. Fail “objective mismatch” if MSE student matches reward student on sealed VQA.
3. **Architecture swap:** Tiny FiLM vs UNet-LoRA, **same MSE**. Fail “architecture confound” if LoRA still cosine&lt;0.1 and VQA≤random.
4. **Single-prompt ceiling:** Reconfirm 12-seed memorize &lt;0.015 MSE; then evaluate that prompt-specific mapper on **held-out seeds of other prompts** (must fail) vs same prompt held-out seeds (must succeed).
5. **Surrogate audit:** Rank methods by val MSE vs by VQA; Spearman near 0 or negative supports MSE–utility mismatch.
6. **Short-TTO ladder:** If 10-step ReNO already exceeds random VQA by ≥0.03 while MSE mappers do not, promote path shifts from MSE amortization to TTO/reward amortization.

## 8. Recommended paths (3–6) that could move metrics distinguishably

1. **GPU short-TTO / partial ReNO** on sealed prompts (steps 5/10/20) — highest chance of **VQA** movement under current compute freeze for large training.
2. **True HyperNoise reward-tilt LoRA** on SD-Turbo (not supervised residual MSE) once GPU returns.
3. **Objective ablation:** UNet-LoRA + MSE vs UNet-LoRA + reward on the same prompt pool — decisive for hypothesis ranking.
4. **Stop promoting** identity-collapse checkpoints; keep MSE≪0.03 as a stretch diagnostic, elevate **VQA vs random** as primary promote gate.
5. **If scaling:** prioritize **unique prompts** (expscale-0 + later waves) into a **reward** trainer, not more FiLM-MSE epochs. Do not spend on OpenRouter images for mapper targets.
6. **Optional:** image/feature distillation λ-sweep only after a measured VRAM gate through frozen \(G\).

## 9. Unresolved assumptions / risks

- Official CompBench equivalence of vqav9 scores is compatibility-adapted (report disclosure).
- Teacher intermediate latents unavailable → no trajectory ranking distill (`IMPROVEMENT_LOG.md`).
- Primary expscale-0 unfinished; secondary quota blocked until 2026-12-05.
- Author GenEval / CompBench numbers from papers are **not** transferable onto our sealed split without matched re-runs.
- Gate MSE≪0.03 may be miscalibrated relative to natural ‖\(z-z^\*\)‖²≈0.0415.

## 10. Source index (stable)

**Measured:**  
`artifacts/hypernoise_{local_v1,expscalev2_shard2_v1,merged_v1,merged_v2,merged_v2_dedup}/summary.json`  
`artifacts/mapper_export_merged_{v1,v2,v2_dedup}/manifest.json`  
`artifacts/teacher_403_recovery_note.json`  
`artifacts/IMPROVEMENT_LOG.md`  
`artifacts/research_method_pivot_hypernoise_v1.md`  
`artifacts/kaggle_vqa_v9_primary/vqa_summary.json`  
`reports/results/{improvement_campaign_2026-11-30.tex,auto/heldout_*.tex}`  
`reports/report-body.tex`  
`src/{hypernoise_residual.py,train_hypernoise_local.py,short_tto_runner.py}`

**Literature notes:** `research/notes/lit_depth_hypernoise_amortization.md`, `research/notes/hypotheses.md`
