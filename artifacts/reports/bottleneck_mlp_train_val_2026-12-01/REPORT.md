# Bottleneck-MLP residual mapper — train vs validation report

**Date:** 2026-12-01  
**Status:** Diagnostic / not a promotion. **Not** official Equal-cat BLIP-VQA.  
**Goal bar unchanged:** random Equal-cat **0.6135**, teacher **~0.7427**.

## Setup

| Item | Value |
|------|-------|
| Export | `artifacts/mapper_export_expscale_partial_v1` (joint ReNO teacher) |
| Train / eval | **720 / 151** (this export has **no sealed test** split; validation = held-out eval) |
| Model | Bottleneck residual MLP (512-d, zero-init last layer → starts at identity) |
| Loss | Latent MSE predicting teacher `z*` from `(z0, prompt_emb)` |
| Device | CPU train + CPU SD-Turbo 1-step decode |
| Related capacity finding | FiLM M1 barely memorizes **one** pair; same MLP memorizes one pair to ~1e-5 Δ MSE |

> **Naming:** “Eval set” below = **validation** split. There is no separate CompBench sealed test in this partial export; do not confuse with Equal-cat held-out VQA.

## Training curves

![training curves](training_curves.png)

| Epoch | Train MSE | Val MSE | Train Δ% vs id | Val Δ% vs id |
|------:|----------:|--------:|---------------:|-------------:|
| 1 | 0.03969 | 0.04115 | +5.45% | -0.10% |
| 2 | 0.03324 | 0.04142 | +20.83% | -0.77% |
| 3 | 0.02832 | 0.04140 | +32.53% | -0.73% |
| 4 | 0.02414 | 0.04150 | +42.51% | -0.95% |
| 5 | 0.02078 | 0.04154 | +50.50% | -1.06% |
| 6 | 0.01841 | 0.04156 | +56.14% | -1.12% |
| 7 | 0.01654 | 0.04159 | +60.59% | -1.18% |
| 8 | 0.01517 | 0.04161 | +63.86% | -1.22% |

## MSE improvement summary

| Split | Identity MSE | Best checkpoint | Last (ep8) | Best vs identity |
|-------|-------------:|----------------:|-----------:|-----------------:|
| **Train** | 0.04198 | ep1 train MSE 0.03969 | **0.01517** | last: **+63.9%** |
| **Validation (eval)** | 0.04111 | **0.04115** (ep1) | 0.04161 | best: **-0.10%** |

**Headline:** training MSE falls sharply (**~64%** better than identity by ep8). Validation **never beats identity** in a meaningful way — best val is ≈ identity / slightly **worse**, and longer training makes val **worse** while train keeps improving.

## Qualitative samples

Left→right: **identity `z0`** | **MLP @ best-val** | **MLP @ last (overfit)** | **teacher `z*`**

### `color_train:365` — **train**

**Prompt:** a gray elephant and a pink flamingo

| vs teacher z* | identity | MLP @ best val (ep1) | MLP @ last (ep8) |
|---|---:|---:|---:|
| latent MSE | 0.05042 | 0.04875 | 0.01441 |

![color_train:365](samples/train_color_train_365_90000520_grid.png)
### `color_train:370` — **train**

**Prompt:** a red bird and a blue cardinal

| vs teacher z* | identity | MLP @ best val (ep1) | MLP @ last (ep8) |
|---|---:|---:|---:|
| latent MSE | 0.05012 | 0.04640 | 0.01090 |

![color_train:370](samples/train_color_train_370_10642310_grid.png)
### `color_train:490` — **train**

**Prompt:** a black bear and a brown nose

| vs teacher z* | identity | MLP @ best val (ep1) | MLP @ last (ep8) |
|---|---:|---:|---:|
| latent MSE | 0.05903 | 0.05474 | 0.01687 |

![color_train:490](samples/train_color_train_490_16298450_grid.png)
### `color_val:146` — **eval**

**Prompt:** a green bus and a yellow tree

| vs teacher z* | identity | MLP @ best val (ep1) | MLP @ last (ep8) |
|---|---:|---:|---:|
| latent MSE | 0.04147 | 0.04157 | 0.04184 |

![color_val:146](samples/eval_color_val_146_42389493_grid.png)
### `color_val:205` — **eval**

**Prompt:** a blue bird and a yellow canary

| vs teacher z* | identity | MLP @ best val (ep1) | MLP @ last (ep8) |
|---|---:|---:|---:|
| latent MSE | 0.04199 | 0.04206 | 0.04292 |

![color_val:205](samples/eval_color_val_205_20665009_grid.png)
### `color_val:21` — **eval**

**Prompt:** a brown elephant and a red suitcase

| vs teacher z* | identity | MLP @ best val (ep1) | MLP @ last (ep8) |
|---|---:|---:|---:|
| latent MSE | 0.03388 | 0.03416 | 0.03450 |

![color_val:21](samples/eval_color_val_21_57945343_grid.png)


## Why train and validation disagree

1. **Teacher residuals are seed-specific.** Within-prompt Δ = `z*−z0` directions across seeds are nearly **orthogonal** (mean cos ≈ **0.01**; see `artifacts/teacher_residual_stats_2026-12-01/`). A deterministic map that memorizes train `(z0, prompt)→z*` does not share a transferable “binding direction” to new seeds/prompts.
2. **High-dimensional weak signal.** `z*` stays ~**0.98** cosine to `z0`; Δ explains only ~**4%** of latent variance. Easy to overfit idiosyncratic noise-like corrections on 720 pairs; hard to find a rule that helps unseen pairs.
3. **Capacity asymmetry.** The bottleneck MLP **can** memorize (train MSE ↓). FiLM M1 **underfits** even a single pair. Neither yields holdout latent-MSE gains — underfitting and overfitting fail for different reasons, same eval outcome: **≈ identity**.
4. **Wrong proxy for CompBench.** Latent MSE ≠ attribute/noun binding. Prior IR-only TTO raised ImageReward while binding failed; here latent train fit also fails to move eval toward teacher binding.

## What would actually help (ranked)

| Lever | Why it might help | Caveat |
|-------|-------------------|--------|
| **More diverse teacher pairs** (full sealed train, more seeds/prompts) | Reduces memorization of idiosyncratic Δ; needed for any amortizer | Still fails if Δ remains multi-modal / nearly orthogonal across seeds |
| **Seed-/z0-conditional multi-sample models** (CVAE/diffusion on Δ, pick among K samples) | Matches multi-modal residual geometry | Needs a **selection** signal (joint reward / BLIP), not latent MSE alone |
| **Don't promote on latent MSE** | Train/val MSE already shows MSE is a bad gate | Use decode + **official Equal-cat BLIP-VQA** |
| **Longer training alone** | **Does not help** — curves show val worsens as train improves | Stop early ≈ identity; not a path to Equal-cat |
| **Larger FiLM width/depth alone** | Already plateaued at +0.2–0.4% vs identity | Architecture change > scale |
| **Dec 5 joint ReNO gate + BLIP** | Measures the real objective (binding) | Primary path while GPU quota refreshes |

## Visual Read notes (agent-inspected)

- **Train `color_train:365`** (*gray elephant + pink flamingo*): `z0` / MLP@best still show color bleed (pinkish elephant, fused textures). **MLP@last** moves close to **teacher** composition (cropped gray trunk + stylized pink flamingo) — consistent with **train memorization** of that pair’s Δ.
- **Eval `color_val:205`** (*blue bird + yellow canary*): `z0`, MLP@best, and MLP@last stay in the same painterly family (near identity); **teacher** jumps to a different graphic style with clearer blue/yellow split. Held-out mapping does **not** recover teacher binding/style.
- Pattern matches the curves: overfit can chase teacher on **seen** pairs; **eval** stays ≈ identity.

## Honest bottom line

- **Samples:** best-val MLP panels look like **identity**; last-epoch can match teacher on **train** pairs but not on **eval**.
- **MSE:** large **train** improvement (~**+64%** vs identity by ep8), **no** useful **val** improvement (slightly negative).
- **Longer training alone does not help** eval — it widens the train/val gap.
- **Equal-cat:** unchanged; this report is **not** evidence of beating **0.6135**.
- **No sealed test split** in this export: eval = validation (151). Sealed CompBench/Equal-cat test remains separate (Dec 5 BLIP path).

## Artifacts

- Curves: `training_curves.png`
- Metrics: `metrics.json`
- Checkpoints: `best.pt`, `last.pt`
- Samples: `samples/*_grid.png`
- Script: `src/report_bottleneck_mlp_train_val.py`
