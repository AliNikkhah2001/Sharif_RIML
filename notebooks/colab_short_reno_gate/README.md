# Colab joint ReNO gate (same recipe as Kaggle Dec-5 screen)

**Purpose:** Run the proven **50-point joint four-reward** Phase-A screen on Colab Pro / Pro+ (A100) without redesigning the method.

This is **not** ImageReward-only TTO. Local IR-only already lifted scores (+0.91) while CompBench binding failed (lanterns / missing bird / square tin). Do not spend Colab units on IR-only or supervised MSE mappers.

## Recipe (frozen)

| Knob | Value |
|------|-------|
| Mode | `joint` |
| Points | **50** (49 SGD updates) |
| Opt | SGD lr 5, momentum 0.9, Nesterov, grad clip 0.1 |
| Rewards | HPS 5, ImageReward 1, CLIP 1, PickScore 0.05 |
| Decode | SD-Turbo, guidance 0, 1 step, 512 |
| Prompts | 15 embedded vqav9 gate prompts × 1 seed |
| Pass | Human noun Read (bird, square tin, volcano, …). **Not** ΔIR. |
| Equal-cat | Still **0.6135** / teacher **0.7427** until a later 180-image BLIP run |

Measured T4 teacher opt ≈ **72–80 s/prompt** → 15 prompts ≈ **0.30–0.35 GPU-h** (+ model load). A100 is typically similar or faster; budget **~1 GPU-h** for Phase A including downloads.

## Colab units (planning)

| Tier | A100-80≈ | Fits Phase A (1 h) | Fits full 1440-pair teacher (~35 h) | Fits + Equal-cat VQA |
|------|----------|--------------------|--------------------------------------|---------------------|
| Pro (~13–15 h) | Yes | Yes | No (partial only) | Screen + VQA yes |
| Pro+ (~80–85 h) | Yes | Yes | Yes | Yes |

**Buy Pro** to prove the path. **Buy Pro+** only after Phase A binding Read looks better than IR-only.

## Run on Colab

1. Runtime → GPU (A100 if offered).
2. Upload this folder **or** `git clone` the repo and `cd notebooks/colab_short_reno_gate`.
3. Open `colab_short_reno_gate.ipynb` and run all.
4. Artifacts land in `/content/short_reno_gate/` (override with `RIML_GATE_OUT`).
5. Copy the folder to Drive; do not claim Equal-cat from 15 images.

## Same as Kaggle

Kernel twin: `notebooks/kaggle_short_reno_gate` / `alinikkhah2001/reno-short-multireward-gate-v1`.  
If Kaggle GPU returns first (2026-12-05), push that kernel instead — identical science.

### Colab Pro can also extend *Kaggle* quota (when linked)

Linking an active Colab Pro / Pro+ subscription to Kaggle adds **+15 / +30 GPU-h per week on Kaggle** (same Kaggle hardware; does **not** spend Colab compute units). Official path: Kaggle notebook editor → **File → Link to Colab**. See Kaggle blog “Level Up Your Compute… with Colab Pro”.

Standalone Colab Pro still gives you Colab CUDA (A100 when offered) for this notebook even if the Kaggle link bonus fails to appear.

### Local MPS note (2026-12-01)

Laptop joint four-reward TTO is **blocked** (fp32 MPS OOM ~20 GiB; fp16 hung). Do not treat local MPS smoke as Phase A.
